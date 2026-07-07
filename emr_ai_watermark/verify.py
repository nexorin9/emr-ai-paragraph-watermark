"""M9 · 越权改写红牌判定 + 故障降级（verify.py）。

M9 是整个签名链路的「红牌判定」层。本模块在 ``extract_paragraph``
（dual-channel 提取）之上加一层 **端到端验签 + 篡改检测**，输出最终
``Verdict`` 与人可读 ``reasons[]``，让质控员 5 秒读懂「这段 AI 是真是假
/ 是否被改写 / 签名方是谁」。

核心职责
========

1. **完整验签** — 重算 payload bytes（``canonical_payload(meta)``），
   调用 :func:`crypto.ed25519_verify` 对 Ed25519 签名做验签。
2. **双通道提取 + 篡改检测** — 调用 :func:`extract.extract_paragraph`
   取出 zwc payload（16 字节），与从 ``expected_payload`` 重建出的
   期望 zwc payload（也是 16 字节）逐位比对。
   **任何 1 bit 替换即触发红牌（RED）**。
3. **越权改写 / 字段被篡改检测** — 额外检查 ``expected_payload`` 中的
   字段（``prompt_hash`` / ``agent_id``）是否与 registry 反查结果
   一致；任一不匹配 → 红牌。
4. **签名 key 不匹配** — 公钥指纹与已知 allow-list 不匹配 → 红牌。
5. **4 路径分级 verdict**：GREEN / YELLOW / RED / UNKNOWN。
6. **「不冒充通过」硬约束** — 双通道均无指纹 + 无签名 → UNKNOWN。

ZwC payload ↔ Canonical payload 注意
====================================

本模块涉及的「payload」有两种**完全不同的字节序列**：

* **ZwC payload（16 B）** — 由 :func:`embed.build_payload_bytes` 构造：
    ``SM3(prompt_hash)[:12] + SHA1(agent_id)[:2] + (year*12 + month) BE``
  被注入到文本末尾的零宽字符流中。

* **Canonical payload（变长）** — 由 :func:`crypto.canonical_payload`
  把 5 字段 dict 序列化成 JSON 字符串，**这是 Ed25519 签名的实际
  数据**。

篡改检测时**不能**把 extracted zwc payload 与 canonical payload bytes
做字节级比对（一个是 16 字节紧凑结构，另一个是 JSON 序列化）。本模块
分别在两条独立通道内做断言：

* 通道 A — Ed25519(canonical_payload_bytes, signature) → sig_valid
* 通道 B — extracted_zwc_payload == rebuilt_expected_zwc_payload
* 通道 C — extract_paragraph() 反查结果与 expected_payload 字段一致

降级路径映射
============

==========================  =====================  =====================
extract fallback_path       signature_valid=True    signature_valid=False
==========================  =====================  =====================
both                        GREEN                   RED
zwc_only                    YELLOW                  RED
paraphrase_only             YELLOW                  RED
neither                     UNKNOWN                 RED
zwc_bit_replaced(短)         RED（短路）             RED
field_mismatch (短)           RED（短路）             RED
==========================  =====================  =====================

「不冒充通过」硬约束
===================

当 ``fallback_path == NEITHER`` 且 ``signature_valid`` 为 ``True`` 时，
仍允许 ``UNKNOWN``；但**禁止**任何形式的 GREEN / YELLOW 冒充通过。
即便 zwc_payload 完美匹配、字段一致，只要双通道没有把指纹反查到
已注册 agent，便一律「不冒充通过」。
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Union

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PublicKey,
)

from .crypto import (
    CANONICAL_PAYLOAD_FIELDS,
    Ed25519Error,
    canonical_payload,
    ed25519_verify,
)
from .embed import EmbeddedParagraph, FallbackPath, ParagraphMeta
from .extract import ExtractResult, Verdict, extract_paragraph
from .paraphrase import ParaphraseDiff
from .registry import PromptRegistry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 异常类
# ---------------------------------------------------------------------------


class VerifyError(Exception):
    """verify 模块通用异常基类。"""


class VerifyConfigError(VerifyError):
    """verify_signed_paragraph / verify_embedded 配置错误。"""


class TamperEvidence(VerifyError):
    """越权改写 / 字段被篡改时抛出的可携带证据的异常（默认不抛出，仅记录 reasons）。"""


# ---------------------------------------------------------------------------
# 公钥指纹工具（与 crypto._public_fp 一致：SHA256(SubjectPublicKeyInfo DER)）
# ---------------------------------------------------------------------------


def pubkey_fingerprint(pub_path: Union[str, Path]) -> str:
    """计算公钥 PEM 的指纹 ``SHA256(SubjectPublicKeyInfo DER) hex``。

    与 :func:`crypto.ed25519_keygen` 输出的 ``KeyPair.public_fp_hex``
    **完全一致**，方便 allow-list 比对。

    Args:
        pub_path: 公钥 PEM 文件路径。

    Returns:
        64 字符小写 hex。

    Raises:
        VerifyConfigError: 文件不存在 / 解析失败。
    """
    p = Path(pub_path)
    if not p.exists() or not p.is_file():
        raise VerifyConfigError(f"公钥文件不存在或不是文件：{p}")
    try:
        pem = p.read_bytes()
    except OSError as exc:
        raise VerifyConfigError(f"读取公钥失败：{p}：{exc}") from exc
    try:
        pub_key = serialization.load_pem_public_key(pem)
    except (ValueError, TypeError) as exc:
        raise VerifyConfigError(f"解析公钥 PEM 失败：{p}：{exc}") from exc
    if not isinstance(pub_key, Ed25519PublicKey):
        raise VerifyConfigError(
            f"公钥不是 Ed25519 类型：{type(pub_key).__name__}"
        )
    der = pub_key.public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return hashlib.sha256(der).hexdigest()


# ---------------------------------------------------------------------------
# 验证结果数据契约
# ---------------------------------------------------------------------------


@dataclass
class VerifyResult:
    """verify_signed_paragraph / verify_embedded 的输出。

    Attributes:
        paragraph_id: 输入段落 ID。
        level: 4 路径 verdict（GREEN / YELLOW / RED / UNKNOWN）。
        reasons: 人可读判定原因（按顺序拼接）。
        signature_valid: 签名验签结论（None = 未验签；True / False）。
        signature_pub_fingerprint: 验签使用的公钥指纹（与 KeyPair.public_fp_hex 一致）。
        zwc_extracted: 零宽通道是否成功提取（双通道中至少能解码出 16 字节）。
        paraphrase_extracted: 同义改写通道是否成功命中。
        fallback_path: 4 路径降级枚举（与 extract.ExtractResult 一致）。
        matched_agent_id: 命中 agent_id；neither 或 RED 短路时强制 None。
        matched_prompt_hash: 命中 prompt_hash；同上。
        matched_created_at: 命中 created_at 月份（YYYY-MM）。
        tamper_detected: bool = 是否检测到 zwc payload 篡改 / 字段被篡改。
        tamper_kind: 篡改类型（zwc_bit_replaced / field_mismatch /
            signature_mismatch / payload_canonical_mismatch / pubkey_unreadable /
            allow_list_mismatch / unknown）。
        zwc_payload_hex: 提取出的 zwc payload hex（32 字符 = 16 字节）。
        expected_zwc_payload_hex: 从 expected_payload 重建出的期望 zwc payload hex。
        expected_payload_hex: expected payload 的 canonical bytes hex（截断 64 字符）。
        notes: 兼容 extract.ExtractResult.to_dict 输出（人可读）。
    """

    paragraph_id: str = ""
    level: Verdict = Verdict.UNKNOWN
    reasons: list[str] = field(default_factory=list)
    signature_valid: Optional[bool] = None
    signature_pub_fingerprint: str = ""
    zwc_extracted: bool = False
    paraphrase_extracted: bool = False
    fallback_path: FallbackPath = FallbackPath.NEITHER
    matched_agent_id: Optional[str] = None
    matched_prompt_hash: Optional[str] = None
    matched_created_at: Optional[str] = None
    tamper_detected: bool = False
    tamper_kind: str = ""
    zwc_payload_hex: str = ""
    expected_zwc_payload_hex: str = ""
    expected_payload_hex: str = ""
    notes: str = ""

    @property
    def is_green(self) -> bool:
        """便捷判断：是否 GREEN（双通道命中 + 签名通过）。"""
        return self.level == Verdict.GREEN

    @property
    def is_yellow(self) -> bool:
        """便捷判断：是否 YELLOW（单通道命中 + 签名通过）。"""
        return self.level == Verdict.YELLOW

    @property
    def is_red(self) -> bool:
        """便捷判断：是否 RED（签名失败 / 篡改 / 字段不匹配）。"""
        return self.level == Verdict.RED

    @property
    def is_unknown(self) -> bool:
        """便捷判断：是否 UNKNOWN（不冒充通过）。"""
        return self.level == Verdict.UNKNOWN

    def short_reason(self) -> str:
        """返回单行人可读判定原因，便于日志 / CLI 摘要。"""
        return " | ".join(self.reasons) if self.reasons else "(no reasons)"

    def to_dict(self) -> dict:
        """序列化为 JSON-safe 字典（供 audit / report 复用）。"""
        return {
            "paragraph_id": self.paragraph_id,
            "level": self.level.value,
            "signature_valid": self.signature_valid,
            "signature_pub_fingerprint": self.signature_pub_fingerprint,
            "zwc_extracted": self.zwc_extracted,
            "paraphrase_extracted": self.paraphrase_extracted,
            "fallback_path": self.fallback_path.value,
            "matched_agent_id": self.matched_agent_id,
            "matched_prompt_hash": self.matched_prompt_hash,
            "matched_created_at": self.matched_created_at,
            "tamper_detected": self.tamper_detected,
            "tamper_kind": self.tamper_kind,
            "zwc_payload_hex": self.zwc_payload_hex,
            "expected_zwc_payload_hex": self.expected_zwc_payload_hex,
            "expected_payload_hex": self.expected_payload_hex,
            "reason": self.short_reason(),
        }


# ---------------------------------------------------------------------------
# 篡改检测工具
# ---------------------------------------------------------------------------


def _sm3_first_n_bytes_local(data: bytes | str, n: int) -> bytes:
    """计算 SM3 摘要并返回前 n 字节（与 embed.py 镜像）。"""
    from gmssl import func as gmssl_func
    from gmssl import sm3 as gmssl_sm3

    if isinstance(data, str):
        data = data.encode("utf-8")
    hex_str = gmssl_sm3.sm3_hash(gmssl_func.bytes_to_list(data))
    raw = bytes.fromhex(hex_str)
    if len(raw) < n:
        raise ValueError(f"SM3 输出 {len(raw)} 字节不足 {n} 字节")
    return raw[:n]


def _agent_id_hash_2bytes_local(agent_id: str) -> bytes:
    """对 agent_id 计算稳定 2 字节 hash（SHA1 前 2 字节）。"""
    return hashlib.sha1(agent_id.encode("utf-8")).digest()[:2]


def _month_to_2bytes_local(created_at: str) -> bytes:
    """将 ``YYYY-MM`` 或 ISO 8601 中的月份编码为 2 字节。

    占位符（无 YYYY-MM 模式）→ 0x0000。
    """
    import re

    if not created_at:
        return (0).to_bytes(2, "big")
    m = re.search(r"(?P<year>\d{4})-(?P<month>\d{2})", created_at)
    if not m:
        return (0).to_bytes(2, "big")
    year = int(m.group("year"))
    month = int(m.group("month"))
    value = (year * 12 + month) & 0xFFFF
    return value.to_bytes(2, "big")


def _build_zwc_payload_from_dict(expected: dict) -> bytes:
    """从 expected_payload dict 重建 16 字节 zwc payload。

    与 :func:`embed.build_payload_bytes` 输出一致。
    """
    prompt_hash = expected.get("prompt_hash", "") or ""
    agent_id = expected.get("agent_id", "") or ""
    created_at = expected.get("created_at", "") or ""
    prompt_bytes = _sm3_first_n_bytes_local(prompt_hash, 12)
    agent_bytes = _agent_id_hash_2bytes_local(agent_id)
    month_bytes = _month_to_2bytes_local(created_at)
    return prompt_bytes + agent_bytes + month_bytes


def _has_zwc_marker(text: str) -> bool:
    """检测文本是否含零宽字符。"""
    if not text:
        return False
    ZWC_CHARS = ("​", "‌", "‍", "﻿")
    return any(c in text for c in ZWC_CHARS)


def _extract_zwc_payload_for_verify(text: str) -> bytes:
    """提取 zwc payload bytes（verify 用），失败抛异常由调用方处理。"""
    from .zwc import ZwcError, decode_zwc_to_payload  # 局部 import 避免循环

    return decode_zwc_to_payload(text)


def _detect_zwc_bit_tamper(extracted: bytes, expected_rebuilt: bytes) -> bool:
    """逐 bit 比对 extracted 与 expected_rebuilt（都是 16 字节）。

    Returns:
        True = 任一 bit 不一致（视为篡改）。
    """
    if len(extracted) < 16 or len(expected_rebuilt) < 16:
        return True
    return extracted[:16] != expected_rebuilt[:16]


# ---------------------------------------------------------------------------
# 核心：端到端验签（dict 输入）
# ---------------------------------------------------------------------------


def verify_signed_paragraph(
    signed_text: str,
    signature: str,
    pub_key: Union[str, Path],
    expected_payload: Union[bytes, dict],
    *,
    registry: Optional[PromptRegistry] = None,
    known_diffs: Optional[dict[str, ParaphraseDiff]] = None,
    paragraph_id: str = "",
    allowed_pub_fingerprints: Optional[Iterable[str]] = None,
    output_mode: str = "verbose",
) -> VerifyResult:
    """端到端验签主入口 — dict / bytes 两种 expected_payload 输入。

    Args:
        signed_text: 带水印文本（含零宽字符流）。
        signature: Ed25519 签名 hex。
        pub_key: 公钥 PEM 路径。
        expected_payload: 期望被签名的 payload；可传 ``bytes``（已规范化的
            canonical payload）或 ``dict``（本函数自动调用
            :func:`crypto.canonical_payload`）。
        registry: PromptRegistry 实例；用于双通道反查 agent。
        known_diffs: ``agent_id → ParaphraseDiff`` 映射。
        paragraph_id: 段落 ID。
        allowed_pub_fingerprints: 允许的公钥指纹 allow-list；
            ``None`` 表示不限制（PoC），非空列表时不在白名单 → 走 RED。
        output_mode: ``"verbose"`` / ``"minimal"``（仅影响 ``notes`` 详略）。

    Returns:
        :class:`VerifyResult` 实例。

    Notes:
        * 双通道提取失败 + 无签名 → UNKNOWN，**不冒充通过**；
        * 签名失败 / 字段被篡改 / zwc bit 替换 → RED，**短路**返回；
        * 签名有效时按 fallback_path 决定 GREEN / YELLOW。
    """
    if not isinstance(signed_text, str):
        raise VerifyConfigError(
            f"signed_text 必须为 str，实际 {type(signed_text).__name__}"
        )
    if not isinstance(signature, str) or not signature:
        raise VerifyConfigError("signature 必须为非空字符串")

    # ------------------------------------------------------------------
    # 1. 规范化 expected_payload
    # ------------------------------------------------------------------
    reasons: list[str] = []
    if isinstance(expected_payload, dict):
        exp_dict = dict(expected_payload)
        # 补齐 5 字段（用 "" 占位；canonical_payload 不允许 None）
        for f in CANONICAL_PAYLOAD_FIELDS:
            exp_dict.setdefault(f, "")
        try:
            exp_bytes = canonical_payload(exp_dict)
        except Exception as exc:  # noqa: BLE001
            raise VerifyConfigError(f"expected_payload 规范化失败：{exc}") from exc
        # 从 dict 重建 expected zwc payload（独立通道，与 canonical_bytes 无关）
        expected_zwc_payload = _build_zwc_payload_from_dict(exp_dict)
        expected_payload_hex = exp_bytes.hex()[:64]
    elif isinstance(expected_payload, (bytes, bytearray)):
        exp_bytes = bytes(expected_payload)
        if len(exp_bytes) < 16:
            raise VerifyConfigError(
                f"expected_payload bytes 长度 {len(exp_bytes)} < 16，无法做 zwc 篡改检测"
            )
        exp_dict = {f: "" for f in CANONICAL_PAYLOAD_FIELDS}
        # bytes 模式下无法重建 zwc → 留空（仍允许 sig 验证；zwc 篡改检测略过）
        expected_zwc_payload = b""
        expected_payload_hex = exp_bytes.hex()[:64]  # 截断避免单字段过长
    else:
        raise VerifyConfigError(
            f"expected_payload 必须为 bytes 或 dict，实际 {type(expected_payload).__name__}"
        )

    # ------------------------------------------------------------------
    # 2. 公钥指纹 + allow-list
    # ------------------------------------------------------------------
    pub_fp = ""
    try:
        pub_fp = pubkey_fingerprint(pub_key)
    except VerifyConfigError as exc:
        reasons.append(f"pubkey 读取失败：{exc}")
        return _short_red(
            paragraph_id=paragraph_id,
            reasons=reasons,
            pub_fp="",
            sig_valid=None,
            tamper_kind="pubkey_unreadable",
            expected_zwc_payload_hex="",
            expected_payload_hex=expected_payload_hex,
        )

    allow_set: Optional[set[str]] = None
    if allowed_pub_fingerprints is not None:
        allow_set = {fp for fp in allowed_pub_fingerprints if isinstance(fp, str)}
        if allow_set and pub_fp not in allow_set:
            reasons.append(
                f"公钥指纹 {pub_fp[:16]}... 不在 allow-list ({len(allow_set)} 个) 内"
            )
            return _short_red(
                paragraph_id=paragraph_id,
                reasons=reasons,
                pub_fp=pub_fp,
                sig_valid=None,
                tamper_kind="allow_list_mismatch",
                expected_zwc_payload_hex=(
                    expected_zwc_payload.hex() if expected_zwc_payload else ""
                ),
                expected_payload_hex=expected_payload_hex,
            )

    # ------------------------------------------------------------------
    # 3. Ed25519 验签
    # ------------------------------------------------------------------
    sig_valid: Optional[bool]
    try:
        sig_valid = ed25519_verify(pub_key, exp_bytes, signature)
    except Ed25519Error as exc:
        sig_valid = False
        reasons.append(f"Ed25519 验签异常：{exc}")
    except Exception as exc:  # noqa: BLE001
        sig_valid = False
        reasons.append(f"Ed25519 验签未知异常：{exc}")

    if sig_valid is False:
        reasons.append("Ed25519 验签失败 → RED")
        return _short_red(
            paragraph_id=paragraph_id,
            reasons=reasons,
            pub_fp=pub_fp,
            sig_valid=False,
            tamper_kind="signature_mismatch",
            expected_zwc_payload_hex=(
                expected_zwc_payload.hex() if expected_zwc_payload else ""
            ),
            expected_payload_hex=expected_payload_hex,
        )

    # ------------------------------------------------------------------
    # 4. 双通道提取
    # ------------------------------------------------------------------
    extract_res: ExtractResult = extract_paragraph(
        signed_text,
        registry=registry,
        known_diffs=known_diffs,
        paragraph_id=paragraph_id,
        output_mode=output_mode,
    )

    # ------------------------------------------------------------------
    # 5. zwc bit 篡改检测（独立通道 B）
    # ------------------------------------------------------------------
    zwc_payload_hex = ""
    zwc_payload: bytes = b""
    zwc_tampered = False
    if expected_zwc_payload and _has_zwc_marker(signed_text):
        try:
            zwc_payload = _extract_zwc_payload_for_verify(signed_text)
        except Exception:  # noqa: BLE001
            zwc_payload = b""
        if zwc_payload:
            zwc_payload_hex = zwc_payload[:16].hex()
            zwc_tampered = _detect_zwc_bit_tamper(zwc_payload, expected_zwc_payload)

    expected_zwc_hex = expected_zwc_payload.hex() if expected_zwc_payload else ""

    if zwc_tampered:
        reasons.append(
            f"zwc payload 与 expected 不一致（{zwc_payload_hex} != "
            f"{expected_zwc_hex}） → RED"
        )
        reasons.append("zwc bit 篡改检测不通过 → 短路 RED")
        res = VerifyResult(
            paragraph_id=paragraph_id,
            level=Verdict.RED,
            reasons=reasons,
            signature_valid=True,
            signature_pub_fingerprint=pub_fp,
            zwc_extracted=bool(zwc_payload_hex),
            paraphrase_extracted=extract_res.paraphrase_extracted,
            fallback_path=extract_res.fallback_path,
            matched_agent_id=extract_res.matched_agent_id,
            matched_prompt_hash=extract_res.matched_prompt_hash,
            matched_created_at=extract_res.matched_created_at,
            tamper_detected=True,
            tamper_kind="zwc_bit_replaced",
            zwc_payload_hex=zwc_payload_hex,
            expected_zwc_payload_hex=expected_zwc_hex,
            expected_payload_hex=expected_payload_hex,
            notes="; ".join(reasons),
        )
        return res

    # ------------------------------------------------------------------
    # 6. 字段一致性（独立通道 C — 与 zwc / sig 互不耦合）
    # ------------------------------------------------------------------
    field_mismatch_kinds: list[str] = []
    # 仅在「双通道至少一侧成功」时做字段比对（否则 fallback_path=NEITHER → 不冒充）
    if extract_res.fallback_path != FallbackPath.NEITHER:
        if (
            isinstance(exp_dict.get("prompt_hash"), str)
            and exp_dict["prompt_hash"]
            and extract_res.matched_prompt_hash is not None
            and exp_dict["prompt_hash"] != extract_res.matched_prompt_hash
        ):
            field_mismatch_kinds.append("prompt_hash")
        if (
            isinstance(exp_dict.get("agent_id"), str)
            and exp_dict["agent_id"]
            and extract_res.matched_agent_id is not None
            and exp_dict["agent_id"] != extract_res.matched_agent_id
        ):
            field_mismatch_kinds.append("agent_id")

    if field_mismatch_kinds:
        reasons.append(
            f"字段被篡改：{', '.join(field_mismatch_kinds)} 与 "
            f"expected_payload 不匹配 → RED"
        )
        reasons.append("字段被篡改 → 短路 RED")
        res = VerifyResult(
            paragraph_id=paragraph_id,
            level=Verdict.RED,
            reasons=reasons,
            signature_valid=True,
            signature_pub_fingerprint=pub_fp,
            zwc_extracted=bool(zwc_payload_hex),
            paraphrase_extracted=extract_res.paraphrase_extracted,
            fallback_path=extract_res.fallback_path,
            matched_agent_id=extract_res.matched_agent_id,
            matched_prompt_hash=extract_res.matched_prompt_hash,
            matched_created_at=extract_res.matched_created_at,
            tamper_detected=True,
            tamper_kind="field_mismatch",
            zwc_payload_hex=zwc_payload_hex,
            expected_zwc_payload_hex=expected_zwc_hex,
            expected_payload_hex=expected_payload_hex,
            notes="; ".join(reasons),
        )
        return res

    # ------------------------------------------------------------------
    # 7. 决定 verdict（双通道 + 签名组合）
    # ------------------------------------------------------------------
    level = _level_for(
        fallback_path=extract_res.fallback_path,
        signature_valid=True,  # 这里 sig_valid 必为 True（已通过短路）
        tamper_detected=False,
    )

    if level == Verdict.GREEN:
        reasons.append("双通道命中 + 签名通过 → GREEN")
    elif level == Verdict.YELLOW:
        reasons.append(
            f"单通道命中（{extract_res.fallback_path.value}）+ 签名通过 → YELLOW"
        )
    elif level == Verdict.RED:
        reasons.append("签名失败 / 篡改 → RED")
    elif level == Verdict.UNKNOWN:
        reasons.append("双通道未命中且无签名 → UNKNOWN（不冒充通过）")

    notes_text = "; ".join(reasons)
    return VerifyResult(
        paragraph_id=paragraph_id,
        level=level,
        reasons=reasons,
        signature_valid=True,
        signature_pub_fingerprint=pub_fp,
        zwc_extracted=bool(zwc_payload_hex),
        paraphrase_extracted=extract_res.paraphrase_extracted,
        fallback_path=extract_res.fallback_path,
        matched_agent_id=extract_res.matched_agent_id,
        matched_prompt_hash=extract_res.matched_prompt_hash,
        matched_created_at=extract_res.matched_created_at,
        tamper_detected=False,
        tamper_kind="",
        zwc_payload_hex=zwc_payload_hex,
        expected_zwc_payload_hex=expected_zwc_hex,
        expected_payload_hex=expected_payload_hex,
        notes=notes_text,
    )


def _short_red(
    *,
    paragraph_id: str,
    reasons: list[str],
    pub_fp: str,
    sig_valid: Optional[bool],
    tamper_kind: str,
    expected_zwc_payload_hex: str,
    expected_payload_hex: str,
) -> VerifyResult:
    """构造短路径 RED（异常 / 短路场景）。"""
    notes = "; ".join(reasons)
    return VerifyResult(
        paragraph_id=paragraph_id,
        level=Verdict.RED,
        reasons=reasons,
        signature_valid=sig_valid,
        signature_pub_fingerprint=pub_fp,
        fallback_path=FallbackPath.NEITHER,
        matched_agent_id=None,
        matched_prompt_hash=None,
        matched_created_at=None,
        tamper_detected=(tamper_kind in ("zwc_bit_replaced", "field_mismatch")),
        tamper_kind=tamper_kind,
        zwc_payload_hex="",
        expected_zwc_payload_hex=expected_zwc_payload_hex,
        expected_payload_hex=expected_payload_hex,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# EmbeddedParagraph 直入入口
# ---------------------------------------------------------------------------


def verify_embedded(
    embedded: EmbeddedParagraph,
    pub_key: Union[str, Path],
    *,
    registry: Optional[PromptRegistry] = None,
    known_diffs: Optional[dict[str, ParaphraseDiff]] = None,
    allowed_pub_fingerprints: Optional[Iterable[str]] = None,
    output_mode: str = "verbose",
) -> VerifyResult:
    """端到端验签 — EmbeddedParagraph 直入版本。

    自动从 ``embedded`` 构造 ``expected_payload`` 字典：
        paragraph_id / signed_text / agent_id / prompt_hash / created_at
    并调用 :func:`verify_signed_paragraph` 完成验签。

    Args:
        embedded: 嵌入后的段落（须含已签名 ``signature`` 字段）。
        pub_key: 公钥 PEM 路径。
        registry: PromptRegistry 实例。
        known_diffs: ``agent_id → ParaphraseDiff`` 映射。
        allowed_pub_fingerprints: 允许的公钥指纹 allow-list。
        output_mode: ``"verbose"`` / ``"minimal"``。

    Returns:
        :class:`VerifyResult` 实例。
    """
    if not isinstance(embedded, EmbeddedParagraph):
        raise VerifyConfigError(
            f"embedded 必须为 EmbeddedParagraph，实际 {type(embedded).__name__}"
        )
    if not embedded.signature:
        raise VerifyConfigError("embedded.signature 为空，无法验签")
    expected_meta = {
        f: getattr(embedded, f, "") for f in CANONICAL_PAYLOAD_FIELDS
    }
    return verify_signed_paragraph(
        signed_text=embedded.signed_text,
        signature=embedded.signature,
        pub_key=pub_key,
        expected_payload=expected_meta,
        registry=registry,
        known_diffs=known_diffs,
        paragraph_id=embedded.paragraph_id,
        allowed_pub_fingerprints=allowed_pub_fingerprints,
        output_mode=output_mode,
    )


def _level_for(
    fallback_path: FallbackPath,
    signature_valid: Optional[bool],
    tamper_detected: bool,
) -> Verdict:
    """4 路径 + signature_valid + tamper_detected → Verdict。

    短路规则：
        * tamper_detected=True → RED
        * signature_valid=False → RED
        * signature_valid=None 且 NEITHER → UNKNOWN（不冒充通过）
        * otherwise 按 fallback_path 决定 GREEN / YELLOW / UNKNOWN
    """
    if tamper_detected:
        return Verdict.RED
    if signature_valid is False:
        return Verdict.RED
    if fallback_path == FallbackPath.BOTH:
        return Verdict.GREEN if signature_valid is True else Verdict.UNKNOWN
    if fallback_path in (FallbackPath.ZWC_ONLY, FallbackPath.PARAPHRASE_ONLY):
        return Verdict.YELLOW if signature_valid is True else Verdict.UNKNOWN
    # NEITHER：必须 UNKNOWN，绝不冒充通过
    return Verdict.UNKNOWN


# ---------------------------------------------------------------------------
# verify_with_allowed_keys
# ---------------------------------------------------------------------------


def verify_with_allowed_keys(
    signed_text: str,
    signature: str,
    allowed_pub_keys: Iterable[Union[str, Path]],
    expected_payload: Union[bytes, dict],
    *,
    registry: Optional[PromptRegistry] = None,
    known_diffs: Optional[dict[str, ParaphraseDiff]] = None,
    paragraph_id: str = "",
    output_mode: str = "verbose",
) -> VerifyResult:
    """给定多个候选公钥，逐一尝试验签（命中第一个有效签名即返回）。

    Args:
        allowed_pub_keys: 候选公钥 PEM 路径列表。
        其余参数同 :func:`verify_signed_paragraph`。

    Notes:
        * 任一公钥验签成功 + 双通道命中 → GREEN；
        * 全部失败 → RED。
    """
    keys = list(allowed_pub_keys)
    last_res: Optional[VerifyResult] = None
    for pub_key in keys:
        try:
            pub_fp = pubkey_fingerprint(pub_key)
        except VerifyConfigError:
            continue
        res = verify_signed_paragraph(
            signed_text=signed_text,
            signature=signature,
            pub_key=pub_key,
            expected_payload=expected_payload,
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=paragraph_id,
            allowed_pub_fingerprints={pub_fp},  # 仅允许当前这把
            output_mode=output_mode,
        )
        if res.signature_valid is True:
            return res
        last_res = res
    if last_res is not None:
        return last_res
    # 没有任何候选可用
    return _short_red(
        paragraph_id=paragraph_id,
        reasons=["无可用公钥"],
        pub_fp="",
        sig_valid=None,
        tamper_kind="pubkey_unreadable",
        expected_zwc_payload_hex="",
        expected_payload_hex=(
            expected_payload.hex()[:64]
            if isinstance(expected_payload, (bytes, bytearray))
            else ""
        ),
    )


# ---------------------------------------------------------------------------
# 工厂：构造 expected_payload 字典（供外部 / 测试复用）
# ---------------------------------------------------------------------------


def expected_payload_from_meta(
    paragraph_id: str,
    signed_text: str,
    agent_id: str,
    prompt_hash: str,
    created_at: str,
) -> dict:
    """构造 expected_payload 字典（与 ``canonical_payload`` 字段顺序对齐）。

    Returns:
        5 字段 dict，键顺序遵循 :data:`CANONICAL_PAYLOAD_FIELDS`。
    """
    return {
        "paragraph_id": paragraph_id,
        "signed_text": signed_text,
        "agent_id": agent_id,
        "prompt_hash": prompt_hash,
        "created_at": created_at,
    }


def expected_payload_from_paragraph_meta(meta: ParagraphMeta) -> bytes:
    """从 :class:`embed.ParagraphMeta` 直接构造 expected_payload bytes。

    Args:
        meta: ParagraphMeta 实例（text 不参与签名，仅作为元数据）。

    Returns:
        规范化后的 payload bytes（``canonical_payload(meta.to_dict())``）。
    """
    payload_dict = {
        "paragraph_id": meta.paragraph_id,
        "signed_text": "",  # 占位 — 实际签名方应当用真实 signed_text
        "agent_id": meta.agent_id,
        "prompt_hash": meta.prompt_hash,
        "created_at": meta.created_at,
    }
    return canonical_payload(payload_dict)


def expected_zwc_payload_from_dict(expected: dict) -> bytes:
    """从 expected_payload dict 重建 16 字节 zwc payload。

    与 :func:`embed.build_payload_bytes` 在 ``ParagraphMeta(agent_id,
    prompt_hash, created_at)`` 一致；用于 verify 端独立通道 B 篡改检测。
    """
    return _build_zwc_payload_from_dict(expected)


__all__ = [
    "VerifyError",
    "VerifyConfigError",
    "TamperEvidence",
    "VerifyResult",
    "pubkey_fingerprint",
    "verify_signed_paragraph",
    "verify_embedded",
    "verify_with_allowed_keys",
    "expected_payload_from_meta",
    "expected_payload_from_paragraph_meta",
    "expected_zwc_payload_from_dict",
]
