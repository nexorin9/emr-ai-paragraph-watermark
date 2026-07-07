"""M1 · 双通道水印嵌入器（embed.py）。

本模块实现 **M1 双通道水印嵌入**：在病程段落上同时执行

1. **零宽字符通道**（zwc）：把 16 字节 payload 嵌入到去污染文本末尾
   的零宽字符流中；
2. **同义改写通道**（paraphrase）：对原文做轻度同义替换并记录
   before/after diff，作为第二条水印通道。

两条通道互为冗余：任意一条存活即可在 M4 extract 端反查 agent/prompt；
均失败时给出 ``fallback_path = "neither"``，由 extract 端判定为
``verdict = "unknown"`` 而非冒充通过。

Payload 构造（16 字节 = 128 bits，远低于 25 字节上限）：

    bytes 0..12   (12 B)   = SM3(prompt_hash hex)[0:12]    # prompt 指纹
    bytes 12..14  (2 B)    = agent_id 的 sha1 前 2 字节     # agent 编号
    bytes 14..16  (2 B)    = (year * 12 + month)            # created_at 月份

降级策略（fallback_path 枚举）：
    * ``both``           — 双通道均成功
    * ``zwc_only``       — 零宽成功；同义通道无可替换词或全部被医学词表覆盖
    * ``paraphrase_only``— 同义成功；零宽通道抛 ZwcError
    * ``neither``        — 双通道均失败（不冒充通过）

对齐约束：
    * ``fallback_path`` 与 spec.md §4.4 提取结果字段严格一致；
    * ``EmbeddedParagraph.signed_text`` 即「原文（去污染）+ 零宽字符流」，
      在无 zwc 嵌入时退化为 paraphrased_text；
    * ``paraphrase_diff`` 为空时（fallback_path ∈ {zwc_only, neither}）仍
      写入 ``ParaphraseDiff(before=(), after=(), positions=(), engine=...)``
      便于审计追溯「该段落为什么没有 paraphrase diff」。
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Iterable, Optional

from gmssl import func as gmssl_func
from gmssl import sm3 as gmssl_sm3

from .paraphrase import (
    ParaphraseDiff,
    ParaphraseEngine,
    default_engine,
)
from .zwc import (
    ZwcCapacityError,
    ZwcEmptyError,
    ZwcError,
    encode_payload_to_zwc,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 降级路径枚举
# ---------------------------------------------------------------------------


class FallbackPath(str, Enum):
    """4 路径降级枚举，与 spec.md §4.4 fallback_path 字段严格一致。"""

    BOTH = "both"
    ZWC_ONLY = "zwc_only"
    PARAPHRASE_ONLY = "paraphrase_only"
    NEITHER = "neither"


# ---------------------------------------------------------------------------
# 数据契约（输入 / 输出）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParagraphMeta:
    """段落元数据，对齐 spec.md §4.1 输入契约。

    Attributes:
        paragraph_id: 段落 UUID 或 ``para-NNNN`` 形式占位。
        text: 原始可见文本（3-200 字中文病程叙事）。
        agent_id: agent 标识（``agent-{slug}-v{N}``）。
        prompt_hash: prompt 模板 SM3 hex 摘要（64 字符小写）。
        hospital_id: 医院 ID 占位（``H-<EXAMPLE_HOSPITAL>`` 形式）。
        created_at: 签名时间，ISO 8601 字符串或 ``<EXAMPLE_DAY>-01`` 占位。
        signing_key_ref: Ed25519 私钥路径；本任务不直接使用签名，仅留接口
            给 task 6（``crypto.py``）消费；该字段默认空字符串。
    """

    paragraph_id: str
    text: str
    agent_id: str
    prompt_hash: str
    hospital_id: str
    created_at: str
    signing_key_ref: str = ""

    def __post_init__(self) -> None:
        # 基础校验：prompt_hash 必须是 64 字符小写 hex
        if not re.fullmatch(r"[0-9a-f]{64}", self.prompt_hash or ""):
            raise ValueError(
                f"prompt_hash 必须为 64 字符小写 hex，实际 {self.prompt_hash!r}"
            )
        if not self.text or not self.text.strip():
            raise ValueError("text 必须为非空字符串")


@dataclass
class EmbeddedParagraph:
    """嵌入后结构，对齐 spec.md §4.2 输出契约。

    Attributes:
        paragraph_id: 段落 ID（与输入一致）。
        original_text: 原始文本（去污染后、嵌入前）。
        signed_text: 含双通道水印的最终文本（**当 zwc 通道成功时 = 去污染原文
            + 零宽字符流；当 zwc 通道失败时 = paraphrased_text 或 original_text**）。
        signature: Ed25519 签名 hex（本任务留空，由 task 6 填充）。
        zwc_payload: 零宽通道 payload 的 hex 形式（zwc 失败时为空串）。
        paraphrase_diff: 同义改写 diff（paraphrase 失败或无可替换词时为
            ``ParaphraseDiff(before=(), after=(), positions=(), engine=...)``）。
        fallback_path: 4 路径降级枚举。
        agent_id: 与输入一致。
        prompt_hash: 与输入一致。
        created_at: 与输入一致。
        hospital_id: 与输入一致。
        notes: 人可读说明（嵌入过程摘要 + 降级原因）。
    """

    paragraph_id: str
    original_text: str
    signed_text: str
    signature: str = ""
    zwc_payload: str = ""
    paraphrase_diff: ParaphraseDiff = field(
        default_factory=lambda: ParaphraseDiff(
            before=(), after=(), positions=(), engine="none", model_id=""
        )
    )
    fallback_path: FallbackPath = FallbackPath.NEITHER
    agent_id: str = ""
    prompt_hash: str = ""
    created_at: str = ""
    hospital_id: str = ""
    notes: str = ""


# ---------------------------------------------------------------------------
# Payload 构造
# ---------------------------------------------------------------------------


_PAYLOAD_PROMPT_BYTES = 12
_PAYLOAD_AGENT_BYTES = 2
_PAYLOAD_MONTH_BYTES = 2
_PAYLOAD_TOTAL_BYTES = (
    _PAYLOAD_PROMPT_BYTES + _PAYLOAD_AGENT_BYTES + _PAYLOAD_MONTH_BYTES
)
assert _PAYLOAD_TOTAL_BYTES == 16


def _sm3_hex(data: bytes | str) -> str:
    """计算 SM3 摘要并返回 hex（小写）。

    支持 ``bytes`` 与 ``str`` 输入；字符串按 UTF-8 编码。
    """
    if isinstance(data, str):
        data = data.encode("utf-8")
    # gmssl.sm3.sm3_hash 需要 bytes_to_list 后的 list[int]
    return gmssl_sm3.sm3_hash(gmssl_func.bytes_to_list(data))


def _sm3_first_n_bytes(data: bytes | str, n: int) -> bytes:
    """计算 SM3 摘要并返回前 n 字节。"""
    hex_str = _sm3_hex(data)
    raw = bytes.fromhex(hex_str)
    if len(raw) < n:
        raise ValueError(f"SM3 输出 {len(raw)} 字节不足 {n} 字节")
    return raw[:n]


def _agent_id_hash_2bytes(agent_id: str) -> bytes:
    """对 agent_id 计算稳定 2 字节 hash（用于 payload 嵌入）。"""
    h = hashlib.sha1(agent_id.encode("utf-8")).digest()
    return h[:_PAYLOAD_AGENT_BYTES]


_MONTH_RE = re.compile(r"(?P<year>\d{4})-(?P<month>\d{2})")


def _month_to_2bytes(created_at: str) -> bytes:
    """将 ``YYYY-MM`` 或 ISO 8601 中的月份编码为 2 字节（year*12 + month）。

    合法范围：year ∈ [0, 4095], month ∈ [1, 12]（12*4095 + 12 = 49152，远小于 65535）。

    Raises:
        ValueError: created_at 中找不到 ``YYYY-MM`` 模式（占位符 <EXAMPLE_*>
            会进入降级路径，使用 ``year=0, month=0`` 作为占位编码）。
    """
    if not created_at:
        return (0).to_bytes(_PAYLOAD_MONTH_BYTES, "big")
    m = _MONTH_RE.search(created_at)
    if not m:
        # 占位符（如 <EXAMPLE_DAY>-01）回退到 0x0000（占位编码）
        logger.debug(
            "created_at=%r 中未找到 YYYY-MM 模式，使用占位 0x0000", created_at
        )
        return (0).to_bytes(_PAYLOAD_MONTH_BYTES, "big")
    year = int(m.group("year"))
    month = int(m.group("month"))
    value = (year * 12 + month) & 0xFFFF
    return value.to_bytes(_PAYLOAD_MONTH_BYTES, "big")


def build_payload_bytes(meta: ParagraphMeta) -> bytes:
    """构造嵌入 payload（16 字节）。

    Layout:
        bytes 0..12   = SM3(prompt_hash hex)[0:12]
        bytes 12..14  = SHA1(agent_id)[0:2]
        bytes 14..16  = (year * 12 + month) → 2 字节

    Args:
        meta: 段落元数据。

    Returns:
        16 字节 payload bytes。
    """
    prompt_bytes = _sm3_first_n_bytes(meta.prompt_hash, _PAYLOAD_PROMPT_BYTES)
    agent_bytes = _agent_id_hash_2bytes(meta.agent_id)
    month_bytes = _month_to_2bytes(meta.created_at)
    return prompt_bytes + agent_bytes + month_bytes


def payload_to_hex(payload: bytes) -> str:
    """payload bytes → hex 字符串（便于审计 / 报告复用）。"""
    return payload.hex()


def hex_to_payload(hex_str: str) -> bytes:
    """hex 字符串 → payload bytes；非 hex 字符抛 ValueError。"""
    return bytes.fromhex(hex_str)


# ---------------------------------------------------------------------------
# 双通道嵌入主入口
# ---------------------------------------------------------------------------


def _try_zwc_channel(payload: bytes, text: str) -> tuple[bool, str, str, str]:
    """尝试零宽通道嵌入。

    Returns:
        ``(success, signed_text, zwc_payload_hex, error_msg)`` 四元组。
    """
    try:
        signed_text = encode_payload_to_zwc(payload, text)
        return (True, signed_text, payload.hex(), "")
    except (ZwcError, ZwcEmptyError, ZwcCapacityError, ValueError) as exc:
        logger.warning("零宽通道失败：%s", exc)
        return (False, text, "", str(exc))
    except Exception as exc:  # noqa: BLE001
        logger.warning("零宽通道未知异常：%s", exc)
        return (False, text, "", f"unexpected: {exc}")


def _try_paraphrase_channel(
    text: str,
    engine: ParaphraseEngine,
    protected_terms: Iterable[str] | None,
) -> tuple[bool, str, ParaphraseDiff]:
    """尝试同义改写通道。

    Returns:
        ``(success, paraphrased_text, diff)`` 三元组；
        ``success = (diff.before 长度 > 0)``，即「至少做了一处有效替换」。
    """
    paraphrased, diff = engine.paraphrase_with_diff(
        text, protected_terms=protected_terms
    )
    success = len(diff.before) > 0
    return (success, paraphrased, diff)


def embed_paragraph(
    meta: ParagraphMeta,
    text: str | None = None,
    protected_terms: Iterable[str] | None = None,
    paraphrase_engine: ParaphraseEngine | None = None,
    *,
    _force_zwc_failure: bool = False,
    _force_paraphrase_no_swap: bool = False,
) -> EmbeddedParagraph:
    """M1 双通道水印嵌入主入口。

    Args:
        meta: 段落元数据（必填）。若 ``meta.text`` 已含原文，则 ``text`` 参数可省略；
            否则 ``text`` 必须提供。
        text: 原始可见文本（与 ``meta.text`` 二选一，``text`` 优先）。
        protected_terms: 受保护医学术语列表（药名 / 检验 / 影像 / 诊断等），
            传给同义改写通道保护。
        paraphrase_engine: 自定义 ``ParaphraseEngine``；``None`` 时使用
            ``default_engine()``（降级到规则路径）。
        _force_zwc_failure: 仅供测试使用：强制零宽通道失败（模拟超长 payload）。
        _force_paraphrase_no_swap: 仅供测试使用：强制同义通道不产生 swap
            （模拟「全文本均为医学术语」）。

    Returns:
        ``EmbeddedParagraph`` 实例。

    Notes:
        * 4 路径降级策略：见模块 docstring。
        * 即便双通道均失败，仍返回 ``EmbeddedParagraph``（``fallback_path=NEITHER``）；
          由 extract 端判定为 ``verdict=UNKNOWN`` 而非冒充通过。
    """
    if text is None:
        text = meta.text
    if not text or not text.strip():
        raise ValueError("text 必须为非空字符串")

    # 1) 构造 payload
    payload = build_payload_bytes(meta)
    if len(payload) > 16:
        # 防御性检查：当前实现恒为 16 字节
        raise ZwcCapacityError(f"payload 长度 {len(payload)} 超出 16 字节预期")

    # 2) 同义改写通道（默认 engine）
    engine = paraphrase_engine or default_engine()
    notes_parts: list[str] = []

    if _force_paraphrase_no_swap:
        # 测试 hook：跳过 paraphrase（模拟「全部候选词均为医学术语」）
        paraphrase_ok = False
        paraphrased_text = text
        paraphrase_diff = ParaphraseDiff(
            before=(),
            after=(),
            positions=(),
            engine="forced-no-swap",
            model_id=engine.model_name,
        )
        notes_parts.append("paraphrase: forced no swap (test hook)")
    else:
        try:
            paraphrase_ok, paraphrased_text, paraphrase_diff = _try_paraphrase_channel(
                text, engine, protected_terms
            )
            if not paraphrase_ok:
                notes_parts.append(
                    f"paraphrase: no swap (engine={paraphrase_diff.engine})"
                )
            else:
                notes_parts.append(
                    f"paraphrase: {len(paraphrase_diff.before)} swap(s) "
                    f"(engine={paraphrase_diff.engine})"
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("同义改写通道异常：%s", exc)
            paraphrase_ok = False
            paraphrased_text = text
            paraphrase_diff = ParaphraseDiff(
                before=(),
                after=(),
                positions=(),
                engine="error",
                model_id=engine.model_name,
            )
            notes_parts.append(f"paraphrase: exception ({exc})")

    # 3) 零宽通道（输入 = 同义改写后的文本，让两条通道都作用于最终文本）
    if _force_zwc_failure:
        zwc_ok = False
        zwc_payload_hex = ""
        signed_text = paraphrased_text
        notes_parts.append("zwc: forced failure (test hook)")
    else:
        # 选择嵌入零宽的源文本：同义通道成功 → 用 paraphrased_text；
        # 否则用原文（避免双通道同质化）
        source_for_zwc = paraphrased_text if paraphrase_ok else text
        zwc_ok, signed_text, zwc_payload_hex, zwc_err = _try_zwc_channel(
            payload, source_for_zwc
        )
        if zwc_ok:
            notes_parts.append("zwc: ok")
        else:
            notes_parts.append(f"zwc: failed ({zwc_err})")

    # 4) 决定 fallback_path
    if zwc_ok and paraphrase_ok:
        fallback = FallbackPath.BOTH
    elif zwc_ok and not paraphrase_ok:
        fallback = FallbackPath.ZWC_ONLY
    elif paraphrase_ok and not zwc_ok:
        fallback = FallbackPath.PARAPHRASE_ONLY
    else:
        fallback = FallbackPath.NEITHER

    # 5) 构造输出
    notes = " | ".join(notes_parts)
    return EmbeddedParagraph(
        paragraph_id=meta.paragraph_id,
        original_text=text,
        signed_text=signed_text,
        signature="",  # 由 task 6 (crypto.py) 填充
        zwc_payload=zwc_payload_hex,
        paraphrase_diff=paraphrase_diff,
        fallback_path=fallback,
        agent_id=meta.agent_id,
        prompt_hash=meta.prompt_hash,
        created_at=meta.created_at,
        hospital_id=meta.hospital_id,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 工具：构造 mock meta（供测试 / 演示复用）
# ---------------------------------------------------------------------------


def make_demo_meta(
    paragraph_id: str = "demo-001",
    text: str = (
        "患者入院后第3天出现低热，体温波动在37.4–37.8℃之间，"
        "咳嗽较前加重，咳少量白黏痰。"
    ),
    agent_id: str = "agent-rug-check-v1.7",
    prompt_hash: str = "9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e",
    hospital_id: str = "H-<EXAMPLE_HOSPITAL>",
    created_at: str = "2026-04-12T09:18:33+08:00",
) -> ParagraphMeta:
    """构造一个用于 demo / 测试的 ``ParagraphMeta`` 实例。"""
    return ParagraphMeta(
        paragraph_id=paragraph_id,
        text=text,
        agent_id=agent_id,
        prompt_hash=prompt_hash,
        hospital_id=hospital_id,
        created_at=created_at,
    )


# ---------------------------------------------------------------------------
# 审计可追溯：把 EmbeddedParagraph 转 JSON-safe dict
# ---------------------------------------------------------------------------


def embedded_to_dict(embedded: EmbeddedParagraph) -> dict:
    """将 ``EmbeddedParagraph`` 序列化为 JSON-safe 字典（供 audit / 报告复用）。"""
    return {
        "paragraph_id": embedded.paragraph_id,
        "agent_id": embedded.agent_id,
        "prompt_hash": embedded.prompt_hash,
        "created_at": embedded.created_at,
        "hospital_id": embedded.hospital_id,
        "original_text": embedded.original_text,
        "signed_text": embedded.signed_text,
        "signature": embedded.signature,
        "zwc_payload": embedded.zwc_payload,
        "paraphrase_diff": embedded.paraphrase_diff.to_json(),
        "fallback_path": embedded.fallback_path.value,
        "notes": embedded.notes,
    }


__all__ = [
    "FallbackPath",
    "ParagraphMeta",
    "EmbeddedParagraph",
    "build_payload_bytes",
    "payload_to_hex",
    "hex_to_payload",
    "embed_paragraph",
    "make_demo_meta",
    "embedded_to_dict",
]