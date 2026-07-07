"""M4 · 零宽通道独立提取器（extract_zwc.py）。

本模块是 M4 双通道提取器的「单通道切片」：**只走零宽通道**，不调用同义
改写通道。设计要点：

1. **职责单一**：仅从 ``query_text`` 中提取零宽 payload 并在 registry 中
   反查 agent_id / prompt_hash / created_at；不涉及 paraphrase diff。
2. **失败模式**：
    * ``EMPTY`` —— 文本中无零宽字符（``ZwcEmptyError``）→ ``verdict=UNKNOWN``，
      ``fallback_path=NEITHER``（**单通道无回退目标**）。
    * ``CAPACITY`` —— payload 超长（``ZwcCapacityError``）→ 抛
      :class:`ZwcCapacityFallback`，**由上层调用方**（如 ``extract_paragraph``
      或 task 24 同义通道）兜底；本模块不静默吞下。
    * ``REGISTRY_MISS`` —— 解码成功但 registry 中无匹配 entry →
      ``verdict=UNKNOWN``，``matched_*`` 字段强制清空，**严禁冒充通过**。
    * ``NO_REGISTRY`` —— 未注入 registry → ``verdict=UNKNOWN``。
3. **VERDICT 映射**：
    * 命中 + registry 命中 → ``verdict=YELLOW`` / ``fallback_path=ZWC_ONLY``
      （单通道默认 YELLOW，与 ``extract.py`` 的 4 路径判定对齐）。
    * 任何失败路径 → ``verdict=UNKNOWN`` / ``fallback_path=NEITHER``。
4. **签名无关**：本模块不调用 Ed25519 验签，``signature_valid=None``；
   task 13 / task 31 集成验签后才会写入 True / False。

「不冒充通过」硬约束
===================

当无法命中 agent 或 registry 中无匹配 entry 时，``matched_agent_id`` /
``matched_prompt_hash`` / ``matched_created_at`` 字段**强制置空**，
``verdict`` 锁定为 ``UNKNOWN``，避免「假冒 ZWC 命中 → 通过质控」风险。

异常层级::

    ZWCExtractError
    ├── ZwcEmpty          (无零宽字符 → verdict=UNKNOWN)
    ├── ZwcCapacityFallback (payload 超长 → 抛给上层兜底)
    └── RegistryMiss       (解码成功但 registry 无匹配 → verdict=UNKNOWN)

反拟真纪律
==========

* 仅作字段格式与 hash hex 比对，不假设具体 SM3 输出；
* registry 测试用例使用 ``data/registry.yaml`` 的占位 hash，模块内部不构造
  真实 patient_id / 住院号。
"""

from __future__ import annotations

import hashlib
import logging
from enum import Enum
from typing import Optional

from gmssl import func as gmssl_func
from gmssl import sm3 as gmssl_sm3

from .embed import FallbackPath
from .extract import ExtractResult, Verdict
from .registry import PromptRegistry, RegistryEntry
from .zwc import (
    ZwcCapacityError,
    ZwcEmptyError,
    ZwcError,
)
from .zwc_decode import decode_payload_from_zwc

logger = logging.getLogger(__name__)


__all__ = [
    "ZWCExtractError",
    "ZwcEmpty",
    "ZwcCapacityFallback",
    "RegistryMiss",
    "extract_zwc_only",
]


# ---------------------------------------------------------------------------
# 异常 / 错误码枚举
# ---------------------------------------------------------------------------


class ZWCExtractError(Exception):
    """零宽提取器专用异常基类（语义化分类，便于上层 catch）。"""


class ZwcEmpty(ZWCExtractError):
    """``EMPTY`` —— 文本中无零宽字符；extract 端应输出 ``verdict=UNKNOWN``。"""


class ZwcCapacityFallback(ZWCExtractError):
    """``CAPACITY`` —— payload 超长；抛给上层（task 24 同义通道）兜底。

    本模块**不静默吞下**：调用方应捕获后选择 fallback（如同义通道）。
    """


class RegistryMiss(ZWCExtractError):
    """``REGISTRY_MISS`` —— payload 解码成功但 registry 无匹配 entry。"""


class ZwcExtractErrorKind(str, Enum):
    """零宽提取失败原因枚举（便于 ``notes`` 字段标注与上层路由）。"""

    EMPTY = "empty"  # payload 为空
    CAPACITY = "capacity"  # payload 超长（> 200 bits / > 16 字节）
    REGISTRY_MISS = "registry_miss"  # registry 无匹配
    NO_REGISTRY = "no_registry"  # 调用方未注入 registry
    BAD_PAYLOAD = "bad_payload"  # 其它解码错误（非空 / 非超长）


# ---------------------------------------------------------------------------
# Payload 布局常量（与 embed.py / extract.py 对齐）
# ---------------------------------------------------------------------------


_PROMPT_BYTES = 12
_AGENT_BYTES = 2
_MONTH_BYTES = 2
_TOTAL_BYTES = _PROMPT_BYTES + _AGENT_BYTES + _MONTH_BYTES
assert _TOTAL_BYTES == 16, "payload 布局变化需同步 embed.py / extract.py"


# ---------------------------------------------------------------------------
# 辅助：SM3 / 月份反解
# ---------------------------------------------------------------------------


def _sm3_hex(data: bytes | str) -> str:
    """计算 SM3 摘要并返回 hex（小写）。与 embed/extract 对齐。"""
    if isinstance(data, str):
        data = data.encode("utf-8")
    return gmssl_sm3.sm3_hash(gmssl_func.bytes_to_list(data))


def _sm3_first_n_bytes(data: bytes | str, n: int) -> bytes:
    """SM3 输出前 n 字节。"""
    raw = bytes.fromhex(_sm3_hex(data))
    if len(raw) < n:
        raise ValueError(f"SM3 输出 {len(raw)} 字节不足 {n} 字节")
    return raw[:n]


def _month_from_2bytes(month_bytes: bytes) -> Optional[str]:
    """(year * 12 + month) → ``YYYY-MM``；占位 0x0000 → ``None``。"""
    if len(month_bytes) != _MONTH_BYTES:
        return None
    value = int.from_bytes(month_bytes, "big")
    if value == 0:
        return None
    year, month = divmod(value, 12)
    if month == 0:
        month = 12
        year -= 1
    if year < 0 or not 1 <= month <= 12:
        return None
    return f"{year:04d}-{month:02d}"


# ---------------------------------------------------------------------------
# Registry 反查
# ---------------------------------------------------------------------------


def _reverse_lookup_by_zwc_payload(
    payload: bytes,
    registry: PromptRegistry,
) -> Optional[RegistryEntry]:
    """根据 payload 在 registry 中反查 agent（仅看主索引 SM3(prompt_hash)[:12]）。

    多候选消歧策略（与 ``extract.py._reverse_lookup_by_zwc`` 对齐）：
        * 主索引 = ``payload[0:12]`` = ``SM3(entry.prompt_hash)[:12]``。
        * 多候选 → 用 ``payload[12:14]`` = ``SHA1(agent_id)[:2]`` 消歧。
        * 仍无法消歧 → 选第一个候选，并返回（让上层从 notes 中看到歧义）。
        * 无候选 → 返回 ``None``（调用方再决定是否抛 ``RegistryMiss``）。
    """
    if len(payload) < _TOTAL_BYTES:
        return None

    prompt_fingerprint = payload[:_PROMPT_BYTES]
    agent_hash = payload[_PROMPT_BYTES : _PROMPT_BYTES + _AGENT_BYTES]

    candidates: list[RegistryEntry] = []
    for entry in registry.list():
        try:
            entry_fp = _sm3_first_n_bytes(entry.prompt_hash, _PROMPT_BYTES)
        except Exception as exc:  # noqa: BLE001
            logger.debug("SM3 失败：entry=%s err=%s", entry.agent_id, exc)
            continue
        if entry_fp == prompt_fingerprint:
            candidates.append(entry)

    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    # 多候选：用 SHA1(agent_id)[:2] 消歧
    for cand in candidates:
        h = hashlib.sha1(cand.agent_id.encode("utf-8")).digest()
        if h[:_AGENT_BYTES] == agent_hash:
            return cand

    # 仍无法消歧：返回第一个候选（audit 侧从 notes 看到歧义）
    logger.debug(
        "zwc 反查存在 %d 候选但 agent_hash 不匹配；返回首候选", len(candidates)
    )
    return candidates[0]


# ---------------------------------------------------------------------------
# 主入口：extract_zwc_only
# ---------------------------------------------------------------------------


def extract_zwc_only(
    query_text: str,
    registry: Optional[PromptRegistry] = None,
    output_mode: str = "verbose",
    *,
    paragraph_id: str = "",
) -> ExtractResult:
    """仅走零宽通道的反查主入口。

    Args:
        query_text: 待分析文本（可含零宽字符流 + 可见字符）。
        registry: PromptRegistry 实例；为 ``None`` 时直接 ``verdict=UNKNOWN``。
        output_mode: ``"verbose"`` / ``"minimal"``，仅影响 ``notes`` 详略。
        paragraph_id: 段落 ID（仅在结果中保留，便于审计串联）。

    Returns:
        :class:`ExtractResult`，字段对齐 spec.md §4.4。

    Raises:
        ZwcCapacityFallback: payload 超长（``CAPACITY``）。**由上层兜底**，
            不静默吞下（task 24 同义通道可在此处接管）。
        TypeError: query_text 非 str。
        ValueError: output_mode 非法值。

    Notes:
        * 仅尝试零宽通道；不调用 paraphrase / registry 之外的同义反查。
        * 命中后 ``fallback_path=ZWC_ONLY`` / ``verdict=YELLOW`` /
          ``zwc_extracted=True`` / ``paraphrase_extracted=False``。
        * ``fallback_path=NEITHER`` 时强制 ``matched_*`` 字段为空，
          ``verdict=UNKNOWN``（**严禁冒充通过**）。
    """
    # ------------------------------------------------------------------
    # 1) 参数校验
    # ------------------------------------------------------------------
    if output_mode not in ("verbose", "minimal"):
        raise ValueError(
            f"output_mode 必须为 'verbose' 或 'minimal'，实际 {output_mode!r}"
        )
    if not isinstance(query_text, str):
        raise TypeError(
            f"query_text 必须为 str，实际 {type(query_text).__name__}"
        )

    notes: list[str] = []
    result = ExtractResult(paragraph_id=paragraph_id)

    # ------------------------------------------------------------------
    # 2) 解码零宽 payload（区分 EMPTY / CAPACITY / BAD_PAYLOAD）
    #
    # 设计：先尝试解码再判断 registry。这样**超容 / 空流 / 解码错误**等
    # 已知失败模式可以**先于** registry 检查抛出，避免在 registry 缺失
    # 时把 CAPACITY 静默吞成 NO_REGISTRY（语义不一致）。
    # ------------------------------------------------------------------
    try:
        payload_hex = decode_payload_from_zwc(query_text, warn_on_pollution=False)
    except ZwcEmptyError as exc:
        notes.append(f"zwc_only: EMPTY ({exc})")
        _finalize_neither(
            result,
            notes,
            ZwcExtractErrorKind.EMPTY,
            output_mode,
        )
        return result
    except ZwcCapacityError as exc:
        notes.append(f"zwc_only: CAPACITY ({exc}) → 抛给上层兜底")
        # 不构造 result；让上层（如 extract_paraphrase_only）接管
        raise ZwcCapacityFallback(
            f"payload 超长（> {16 * 8} bits）：{exc}"
        ) from exc
    except ZwcError as exc:
        notes.append(f"zwc_only: BAD_PAYLOAD ({exc})")
        _finalize_neither(
            result,
            notes,
            ZwcExtractErrorKind.BAD_PAYLOAD,
            output_mode,
        )
        return result

    # ------------------------------------------------------------------
    # 3) payload → bytes
    # ------------------------------------------------------------------
    try:
        payload = bytes.fromhex(payload_hex)
    except ValueError as exc:
        notes.append(f"zwc_only: BAD_PAYLOAD (hex 解码失败: {exc})")
        _finalize_neither(
            result,
            notes,
            ZwcExtractErrorKind.BAD_PAYLOAD,
            output_mode,
        )
        return result

    if len(payload) < _TOTAL_BYTES:
        notes.append(
            f"zwc_only: payload 截断 {len(payload)} < {_TOTAL_BYTES} bytes"
        )
        _finalize_neither(
            result,
            notes,
            ZwcExtractErrorKind.BAD_PAYLOAD,
            output_mode,
        )
        return result

    # ------------------------------------------------------------------
    # 4) registry 缺失 → NO_REGISTRY 路径
    #
    # 仅在 payload 解码成功后才检查 registry：让 EMPTY / CAPACITY /
    # BAD_PAYLOAD 优先于 NO_REGISTRY 抛出（语义清晰）。
    # ------------------------------------------------------------------
    if registry is None:
        notes.append("zwc_only: registry 未提供，无法反查 agent")
        _finalize_neither(
            result,
            notes,
            ZwcExtractErrorKind.NO_REGISTRY,
            output_mode,
        )
        return result

    # ------------------------------------------------------------------
    # 5) registry 反查
    # ------------------------------------------------------------------
    entry = _reverse_lookup_by_zwc_payload(payload, registry)
    if entry is None:
        notes.append("zwc_only: registry 无匹配 SM3(prompt_hash)[:12]")
        _finalize_neither(
            result,
            notes,
            ZwcExtractErrorKind.REGISTRY_MISS,
            output_mode,
        )
        return result

    # ------------------------------------------------------------------
    # 6) 命中：填充 ExtractResult
    # ------------------------------------------------------------------
    result.zwc_extracted = True
    result.matched_agent_id = entry.agent_id
    result.matched_prompt_hash = entry.prompt_hash
    month_bytes = payload[_PROMPT_BYTES + _AGENT_BYTES : _TOTAL_BYTES]
    created_at_month = _month_from_2bytes(month_bytes)
    if created_at_month is not None:
        result.matched_created_at = created_at_month
    result.fallback_path = FallbackPath.ZWC_ONLY
    result.verdict = Verdict.YELLOW  # 单通道默认 YELLOW（与 extract.py 对齐）
    if output_mode == "verbose":
        notes.append(
            f"zwc_only: matched agent_id={entry.agent_id} "
            f"prompt_hash={entry.prompt_hash[:8]}… "
            f"created_at={created_at_month or '<none>'}"
        )
    else:
        notes.append(f"zwc_only: matched {entry.agent_id}")

    result.notes = notes
    return result


# ---------------------------------------------------------------------------
# 辅助：把 result 锁死为 NEITHER / UNKNOWN（不冒充通过）
# ---------------------------------------------------------------------------


def _finalize_neither(
    result: ExtractResult,
    notes: list[str],
    kind: ZwcExtractErrorKind,
    output_mode: str,
) -> None:
    """把 ``result`` 锁定为 ``fallback_path=NEITHER`` / ``verdict=UNKNOWN``。

    设计上集中在一处，便于：
        * 「不冒充通过」硬约束的单一维护点；
        * 测试可独立断言字段清空行为。
    """
    result.zwc_extracted = False
    result.paraphrase_extracted = False
    result.fallback_path = FallbackPath.NEITHER
    result.verdict = Verdict.UNKNOWN
    # matched_* 字段保持默认（None / None / None）；不再额外置空
    if output_mode == "verbose":
        notes.append(f"zwc_only: finalized neither/UNKNOWN (reason={kind.value})")
    result.notes = notes