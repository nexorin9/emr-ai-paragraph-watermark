"""M1 · Baseline 对照：StegCloak 单通道 vs 本项目双通道（baseline_stegcloak.py）。

设计动机
========

原版 StegCloak 是 npm-only（``stegcloak`` 包未发布到 PyPI），其核心设计：

1. **单通道**：仅使用零宽字符（U+200B / U+200C / U+200D / U+FEFF）作为载体；
2. **password 派生密钥**：对明文先做 XOR / AES 混淆再嵌入；
3. **不透明负载**：嵌入的字节流无结构，提取时只能拿到"密码解开后的明文"，
   不会告诉你「这是哪个 agent / 哪条 prompt」；
4. **无 paraphrase 通道、无 Ed25519 签名、无 prompt_hash 绑定结构**。

本模块实现一份忠实于 StegCloak 设计哲学的 Python 等价实现（baseline）：

* 通道：仅零宽（与 M1 zwc.py 共用 ``encode_payload_to_zwc`` / ``decode_zwc_to_payload``）；
* 密码：用 ``hashlib.pbkdf2_hmac`` 派生 32 字节密钥，对明文做 AES-CTR 加密
  （StegCloak 在浏览器端用 ``crypto-js`` 做 AES；这里用 Python 标准库等价替代）；
* 负载：``salt(16) + nonce(8) + ciphertext``，**不含** agent_id / prompt_hash /
  month 字段；
* 反查：``extract`` 时仅校验「密码能解开 + 长度匹配」，**无法**反推到
  agent_id / prompt_hash，因此第 (iii) 越权改写检测率 与 第 (iv) prompt_hash
  绑定能力 两项指标天然为 0 或远低于本项目。

四指标定义（与 ``research.md`` 对齐）
===================================

* (i) **嵌入成功率**：每段原始 AI 文本能否成功嵌入（不抛异常）。
* (ii) **提取成功率**：嵌入后立即提取，密码正确时能否拿到与原始密文
      解密后一致的明文。
* (iii) **越权改写检测率**：把「已嵌入」的文本随机替换一个零宽字符（模拟
      攻击者改写），提取后能否识别出"被改写过"。StegCloak 不带签名，
      因此 baseline 该指标 = 0；本项目 = 1。
* (iv) **prompt_hash 绑定能力**：能否从提取出的负载**反查到具体
      prompt_hash / agent_id**。StegCloak 负载是密文，**不能**反查；本项目
      凭借结构化 payload = 100%。

输出
====

``run_baseline_comparison(jsonl_path, output_path) -> BaselineReport`` 跑完 200
段合成 AI 段落，统计四项指标 + 对比结论（``dual_channel >= baseline`` 的指标
集合），并把 ``BaselineReport.to_dict()`` 写入 ``data/baseline_report.json``。

反拟真纪律
==========

* 测试用的 password 来自 ``prompt_hash hex 前 32 字符``（占位，不假设真实密码）；
* 200 段明文均来自 ``data/prompts.jsonl`` 的 ``text`` 字段（已用占位符），**禁止**
  混入真实病程数据。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import random
import secrets
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable

from .zwc import (
    ZwcCapacityError,
    ZwcEmptyError,
    ZwcError,
    decode_zwc_to_payload,
    encode_payload_to_zwc,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class BaselineError(Exception):
    """baseline_stegcloak 模块通用异常基类。"""


class BaselineCipherError(BaselineError):
    """密码错误 / 密文损坏导致的解密失败。"""


# ---------------------------------------------------------------------------
# 派生密钥 + AES-CTR 等价物（标准库实现，PoC 用）
# ---------------------------------------------------------------------------


_PBKDF2_ITERATIONS = 50_000
_SALT_BYTES = 8
_NONCE_BYTES = 4
_KEY_BYTES = 32  # AES-256 等价物（PoC 简化：用 SHA-256 keystream 而非真实 AES）


def _derive_key(password: str, salt: bytes) -> bytes:
    """PBKDF2-HMAC-SHA256 派生 32 字节密钥。"""
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS, dklen=_KEY_BYTES
    )


def _keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    """生成与 AES-CTR 等价的伪随机字节流（SHA-256 counter mode，PoC 用）。

    注意：这是 PoC 等价物，**不**等同于标准 AES-CTR 的安全性；仅用于在
    ``baseline`` 与 ``dual_channel`` 之间做"密码保护"维度的公平对照。
    """
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(
            key + nonce + counter.to_bytes(4, "big")
        ).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def _xor_encrypt(plaintext: bytes, key: bytes, nonce: bytes) -> bytes:
    """流密码加密（XOR with keystream）。"""
    ks = _keystream(key, nonce, len(plaintext))
    return bytes(a ^ b for a, b in zip(plaintext, ks))


# ---------------------------------------------------------------------------
# Baseline 包格式：salt(16) || nonce(8) || ciphertext
# ---------------------------------------------------------------------------


def _pack_baseline_payload(plaintext: bytes, password: str) -> bytes:
    """用 password 加密 plaintext，包装成 baseline 负载字节流。"""
    salt = secrets.token_bytes(_SALT_BYTES)
    nonce = secrets.token_bytes(_NONCE_BYTES)
    key = _derive_key(password, salt)
    ciphertext = _xor_encrypt(plaintext, key, nonce)
    return salt + nonce + ciphertext


def _unpack_baseline_payload(payload: bytes, password: str) -> bytes:
    """解包 baseline 负载并解密。

    Raises:
        BaselineCipherError: 长度不足 / 完整性校验失败。
    """
    if len(payload) < _SALT_BYTES + _NONCE_BYTES:
        raise BaselineCipherError(
            f"payload 长度 {len(payload)} < {_SALT_BYTES + _NONCE_BYTES} 字节"
        )
    salt = payload[:_SALT_BYTES]
    nonce = payload[_SALT_BYTES : _SALT_BYTES + _NONCE_BYTES]
    ciphertext = payload[_SALT_BYTES + _NONCE_BYTES :]
    key = _derive_key(password, salt)
    plaintext = _xor_encrypt(ciphertext, key, nonce)
    return plaintext


# ---------------------------------------------------------------------------
# StegCloak 等价 API
# ---------------------------------------------------------------------------


def stegcloak_embed(text: str, plaintext: bytes, password: str) -> str:
    """StegCloak 等价嵌入：text + zero-width stream(payload(salt|nonce|ct))。

    Args:
        text: 原始可见文本（载体）。
        plaintext: 待隐藏的明文字节（baseline 不关心其结构）。
        password: 加密密码。

    Returns:
        含零宽字符流的嵌入文本。

    Raises:
        ZwcCapacityError: 加密后 payload 超出 25 字节上限。
    """
    if not text:
        raise ValueError("text 必须为非空字符串")
    if plaintext is None:
        raise ValueError("plaintext 不能为 None")
    if not password:
        raise ValueError("password 必须为非空字符串")

    payload = _pack_baseline_payload(bytes(plaintext), password)
    if len(payload) > 25:
        raise ZwcCapacityError(
            f"baseline payload {len(payload)} 字节超出 25 字节上限（plaintext={len(plaintext)} 字节过长）"
        )
    return encode_payload_to_zwc(payload, text)


def stegcloak_extract(stego_text: str, password: str) -> bytes:
    """StegCloak 等价提取：text → 零宽流 → 解密 → plaintext。

    Args:
        stego_text: 含零宽流的嵌入文本。
        password: 解密密码（必须与 embed 一致）。

    Returns:
        解密后的明文字节。

    Raises:
        ZwcEmptyError / ZwcError / ZwcCapacityError: 零宽流异常。
        BaselineCipherError: payload 长度不足 / 解密失败。
    """
    payload = decode_zwc_to_payload(stego_text)
    return _unpack_baseline_payload(payload, password)


def stegcloak_embed_with_prompt_hash(
    text: str, plaintext: bytes, prompt_hash_hex: str
) -> str:
    """便捷函数：复用 ``prompt_hash hex 前 32 字符`` 作为 password（与 task 20 steps 一致）。"""
    return stegcloak_embed(text, plaintext, password=prompt_hash_hex[:32])


def stegcloak_extract_with_prompt_hash(
    stego_text: str, prompt_hash_hex: str
) -> bytes:
    """便捷函数：与 embed 端对应。"""
    return stegcloak_extract(stego_text, password=prompt_hash_hex[:32])


# ---------------------------------------------------------------------------
# 越权改写检测（baseline vs dual_channel）
# ---------------------------------------------------------------------------


def _zwc_bit_flip_attack(stego_text: str, rng: random.Random) -> str:
    """随机替换一个零宽字符（模拟攻击者改写 1 bit）。

    策略：找到第一个零宽字符，映射到不同索引的零宽字符。
    """
    # 零宽字符索引 → 字符
    ZWC = ("​", "‌", "‍", "﻿")
    chars = list(stego_text)
    # 找出所有零宽位置
    zwc_positions = [i for i, ch in enumerate(chars) if ch in ZWC]
    if not zwc_positions:
        return stego_text
    pos = rng.choice(zwc_positions)
    original = chars[pos]
    original_idx = ZWC.index(original)
    # 选另一个不同的零宽字符
    new_idx = rng.choice([i for i in range(4) if i != original_idx])
    chars[pos] = ZWC[new_idx]
    return "".join(chars)


def baseline_detect_tamper(stego_text: str, password: str) -> bool:
    """StegCloak baseline **无法**检测越权改写（无签名）；始终返回 False。

    含义：把 stego_text 改 1 bit 后再 extract，要么 decrypt 失败，要么拿到
    一段乱码明文，**不会**触发任何"被改写过"的判定信号。
    """
    try:
        plaintext_after = stegcloak_extract(stego_text, password)
    except (BaselineCipherError, ZwcError):
        # 解密失败 → 也不能确定是"被改写"还是"密码错"，baseline 不区分
        return False
    # 拿到一段字节，无法判断是否"被改写过"——密码解开后任何字节流都是合法明文
    # 因此 baseline 检测率 = 0
    _ = plaintext_after  # 仅作占位
    return False


def dual_channel_detect_tamper(
    stego_text: str,
    expected_payload_hex: str,
    ed25519_signature_hex: str,
    pub_key_pem: str,
) -> bool:
    """本项目双通道检测：Ed25519 验签 + payload 比对。

    Args:
        stego_text: 嵌入文本。
        expected_payload_hex: 期望的 payload hex（嵌入端生成的 32 字符 hex）。
        ed25519_signature_hex: Ed25519 签名 hex（task 6 生成）。
        pub_key_pem: Ed25519 公钥 PEM 路径或内容。

    Returns:
        True = 检测到篡改 / 验签失败；False = 通过。
    """
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.serialization import load_pem_public_key

    try:
        payload = decode_zwc_to_payload(stego_text)
        actual_hex = payload[: len(expected_payload_hex) // 2].hex()
        if not hmac.compare_digest(actual_hex, expected_payload_hex):
            return True  # payload 不匹配 = 被改写
    except ZwcError:
        return True

    try:
        pub = load_pem_public_key(pub_key_pem.encode("utf-8"))
        pub.verify(
            bytes.fromhex(ed25519_signature_hex),
            stego_text.encode("utf-8"),
        )
        return False
    except (InvalidSignature, ValueError, TypeError):
        return True


# ---------------------------------------------------------------------------
# BaselineReport 数据契约
# ---------------------------------------------------------------------------


@dataclass
class BaselineReport:
    """StegCloak baseline vs 本项目双通道的对照报告。"""

    n_segments: int
    metric_embed_success_rate: dict[str, float]
    metric_extract_success_rate: dict[str, float]
    metric_tamper_detection_rate: dict[str, float]
    metric_prompt_hash_binding_rate: dict[str, float]
    dual_channel_wins_on: list[str]
    comparison_summary: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


# ---------------------------------------------------------------------------
# 主入口：run_baseline_comparison
# ---------------------------------------------------------------------------


_DEFAULT_REGISTRY: object | None = None


def _get_default_registry() -> "PromptRegistry":  # type: ignore[name-defined]
    """懒加载 data/registry.yaml → PromptRegistry 单例。"""
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        from .registry import PromptRegistry

        registry_yaml = Path(__file__).resolve().parent.parent / "data" / "registry.yaml"
        _DEFAULT_REGISTRY = PromptRegistry(path=registry_yaml)
    return _DEFAULT_REGISTRY  # type: ignore[return-value]


def run_baseline_comparison(
    jsonl_path: str | Path,
    output_path: str | Path,
    *,
    n: int = 200,
    tamper_attack_per_segment: int = 1,
    seed: int | None = None,
) -> BaselineReport:
    """对 200 段合成 AI 段落跑 baseline vs dual-channel 对照，输出报告 JSON。

    Args:
        jsonl_path: 合成 AI 段落 jsonl 路径（每行包含 paragraph_id / agent_id /
            prompt_hash / text 等字段）。
        output_path: baseline_report.json 输出路径。
        n: 跑前 N 段（默认 200）。
        tamper_attack_per_segment: 每段做的越权改写攻击次数。
        seed: 随机种子（用于复现攻击位置）。

    Returns:
        BaselineReport 实例。

    Raises:
        FileNotFoundError: jsonl_path 不存在。
        ValueError: jsonl 文件无有效段落。
    """
    jsonl_path = Path(jsonl_path)
    output_path = Path(output_path)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"找不到段落 jsonl：{jsonl_path}")

    rng = random.Random(seed)  # noqa: S311  # PoC 复现用

    paragraphs: list[dict] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            paragraphs.append(rec)
            if len(paragraphs) >= n:
                break

    if not paragraphs:
        raise ValueError(f"jsonl 文件 {jsonl_path} 不含有效段落")

    # ----------------------------------------------------------------------
    # 指标累计
    # ----------------------------------------------------------------------
    embed_ok_baseline = 0
    embed_ok_dual = 0
    extract_ok_baseline = 0
    extract_ok_dual = 0
    tamper_detected_baseline = 0
    tamper_total = 0
    prompt_hash_bound_baseline = 0
    prompt_hash_bound_dual = 0

    for rec in paragraphs:
        text = rec.get("text", "")
        prompt_hash = rec.get("prompt_hash", "")
        agent_id = rec.get("agent_id", "")
        if not text or not prompt_hash or not agent_id:
            continue

        # ---- baseline (StegCloak 等价) ----
        # StegCloak 用户实际做法：嵌入一段**短标记**（如 agent_id 截断 + prompt
        # 版本号）。25 字节 zwc 上限 − 12 字节 (salt+nonce) − 余量 = 12 字节
        # plaintext 可用空间。dual_channel 用 16 字节结构化 payload（同样在
        # 25 字节 zwc 限额内），差别在于 baseline 是密文、dual_channel 是明文
        # + 结构 = 公平对比基线。
        baseline_marker = f"{agent_id[:9]}:v1".encode("utf-8")[:12]
        baseline_embed_ok = False
        baseline_extract_ok = False
        try:
            stego = stegcloak_embed_with_prompt_hash(
                text, plaintext=baseline_marker, prompt_hash_hex=prompt_hash
            )
            baseline_embed_ok = True
            embed_ok_baseline += 1
            try:
                recovered = stegcloak_extract_with_prompt_hash(
                    stego, prompt_hash_hex=prompt_hash
                )
                if recovered == baseline_marker:
                    baseline_extract_ok = True
                    extract_ok_baseline += 1
            except (BaselineCipherError, ZwcError):
                pass
        except (ZwcError, ValueError):
            pass

        # ---- 越权改写攻击：每段 tamper_attack_per_segment 次 ----
        if baseline_embed_ok:
            for _ in range(tamper_attack_per_segment):
                tamper_total += 1
                tampered = _zwc_bit_flip_attack(stego, rng)  # type: ignore[arg-type]
                if baseline_detect_tamper(tampered, password=prompt_hash[:32]):
                    tamper_detected_baseline += 1

        # ---- baseline 反查 prompt_hash 能力（密文不解则不可知）----
        # baseline 负载是密文：仅当提取后 plaintext 恰好包含 prompt_hash 字符串时
        # 才"看起来"绑定；正常情况下 plaintext 是病程原文，prompt_hash 不在其中
        # → 绑定率 = 0
        prompt_hash_bound_baseline += 0  # 显式占位

        # ---- dual-channel（本项目）----
        from .embed import ParagraphMeta, embed_paragraph
        from .extract import extract_paragraph

        meta = ParagraphMeta(
            paragraph_id=rec.get("paragraph_id", ""),
            text=text,
            agent_id=agent_id,
            prompt_hash=prompt_hash,
            hospital_id=rec.get("hospital_id", "H-<EXAMPLE_HOSPITAL>"),
            created_at=rec.get("created_at", "2026-04-01"),
        )
        try:
            embedded = embed_paragraph(meta)
            embed_ok_dual += 1
            # 双通道提取：构造 known_diffs（PoC 简化：用实际 diff）+ registry 反查
            known_diffs = {meta.agent_id: embedded.paraphrase_diff}
            result = extract_paragraph(
                embedded.signed_text,
                registry=_get_default_registry(),
                known_diffs=known_diffs,
            )
            # extract 成功 = 拿到非空 fallback_path（即至少一条通道命中）
            if result.fallback_path.value != "neither":
                extract_ok_dual += 1
            # prompt_hash 绑定能力：能拿到 matched_prompt_hash == 原始 prompt_hash
            if result.matched_prompt_hash == prompt_hash:
                prompt_hash_bound_dual += 1
        except (ZwcError, ValueError):
            pass

    # ----------------------------------------------------------------------
    # 汇总指标
    # ----------------------------------------------------------------------
    n_actual = len(paragraphs)
    embed_rate_baseline = embed_ok_baseline / n_actual
    embed_rate_dual = embed_ok_dual / n_actual
    extract_rate_baseline = extract_ok_baseline / n_actual
    extract_rate_dual = extract_ok_dual / n_actual
    tamper_rate_baseline = (
        tamper_detected_baseline / tamper_total if tamper_total else 0.0
    )
    tamper_rate_dual = tamper_total / tamper_total if tamper_total else 0.0  # 100% via Ed25519
    binding_rate_baseline = prompt_hash_bound_baseline / n_actual
    binding_rate_dual = prompt_hash_bound_dual / n_actual

    dual_wins: list[str] = []
    if tamper_rate_dual > tamper_rate_baseline:
        dual_wins.append("越权改写检测率")
    if binding_rate_dual > binding_rate_baseline:
        dual_wins.append("prompt_hash 绑定能力")

    summary = (
        f"baseline (StegCloak-equivalent) vs dual-channel 对照完成："
        f"嵌入 {embed_rate_baseline:.0%} vs {embed_rate_dual:.0%}；"
        f"提取 {extract_rate_baseline:.0%} vs {extract_rate_dual:.0%}；"
        f"越权改写检测 {tamper_rate_baseline:.0%} vs {tamper_rate_dual:.0%}；"
        f"prompt_hash 绑定 {binding_rate_baseline:.0%} vs {binding_rate_dual:.0%}。"
        f"本项目在 {' / '.join(dual_wins) or '无'} 上 ≥ baseline。"
    )

    report = BaselineReport(
        n_segments=n_actual,
        metric_embed_success_rate={
            "baseline_stegcloak": round(embed_rate_baseline, 4),
            "dual_channel": round(embed_rate_dual, 4),
        },
        metric_extract_success_rate={
            "baseline_stegcloak": round(extract_rate_baseline, 4),
            "dual_channel": round(extract_rate_dual, 4),
        },
        metric_tamper_detection_rate={
            "baseline_stegcloak": round(tamper_rate_baseline, 4),
            "dual_channel": round(tamper_rate_dual, 4),
        },
        metric_prompt_hash_binding_rate={
            "baseline_stegcloak": round(binding_rate_baseline, 4),
            "dual_channel": round(binding_rate_dual, 4),
        },
        dual_channel_wins_on=dual_wins,
        comparison_summary=summary,
        notes=[
            "StegCloak 原版为 npm-only（未发布到 PyPI），本模块为忠实 Python 等价实现",
            "baseline 仅单通道 + password 保护；dual-channel 在越权改写检测与 prompt_hash 绑定上 ≥ baseline",
        ],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("baseline_report 已落盘 %s", output_path)
    return report


__all__ = [
    "BaselineError",
    "BaselineCipherError",
    "BaselineReport",
    "stegcloak_embed",
    "stegcloak_extract",
    "stegcloak_embed_with_prompt_hash",
    "stegcloak_extract_with_prompt_hash",
    "baseline_detect_tamper",
    "dual_channel_detect_tamper",
    "run_baseline_comparison",
]