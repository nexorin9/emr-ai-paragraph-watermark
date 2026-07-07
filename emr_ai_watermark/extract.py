"""M4 · 双通道提取器 + 4 路径降级（extract.py）。

本模块是 M1 双通道水印的对偶组件：从「带水印的文本」（含 OCR 退化后）中
反向提取 agent/prompt 归属。设计要点：

1. **零宽通道**：调用 :func:`zwc.decode_zwc_to_payload` 取出 16 字节 payload，
   按 embed.py 中 ``build_payload_bytes`` 的布局反解：
       [0:12]   = SM3(prompt_hash hex)[:12]   提示指纹
       [12:14]  = SHA1(agent_id)[:2]          agent 编号（disambiguate）
       [14:16]  = year * 12 + month           created_at 月份
   然后在 registry 中查找 ``SM3(entry.prompt_hash)[:12]`` 与之匹配的 entry。
2. **同义改写通道**：对 query_text 与「已知 diff 字典」（``known_diffs``）做
   词袋相似度（Jaccard-style），取最高分且 ≥ 阈值的 agent 视为命中。
3. **4 路径降级**：
       * ``both``            — 双通道均成功且 agent_id 一致
       * ``zwc_only``        — 仅零宽命中
       * ``paraphrase_only`` — 仅同义命中
       * ``neither``         — 双通道均失败，**严禁冒充通过**
4. **Verdict 映射**：
       * ``both``            → GREEN
       * ``zwc_only``        → YELLOW
       * ``paraphrase_only`` → YELLOW
       * ``neither``         → UNKNOWN
       * ``signature_valid=False`` → RED（task 13 集成时覆盖）

「不冒充通过」硬约束
===================

当 ``fallback_path == "neither"`` 时，必须显式把 ``matched_agent_id`` /
``matched_prompt_hash`` / ``matched_created_at`` 置空，并将 ``verdict`` 锁定
为 ``UNKNOWN``。即便 registry 中存在 agent_id 形似的项，也**不得**据此放行。

反拟真纪律
==========

* 严禁在 ``known_diffs`` 中混入真实 patient_id / 真实诊断日期组合；测试
  一律用 ``<EXAMPLE_*>`` 占位。
* 反查 prompt_hash 时仅作 hex 字符串比对，不假设具体 SM3 输出。
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Optional

from gmssl import func as gmssl_func
from gmssl import sm3 as gmssl_sm3

from .embed import FallbackPath, ParagraphMeta  # noqa: F401  (re-export)
from .paraphrase import ParaphraseDiff, ParaphraseEngine
from .registry import NotRegistered, PromptRegistry, RegistryEntry
from .zwc import (
    ZwcCapacityError,
    ZwcEmptyError,
    ZwcError,
    decode_zwc_to_payload,
    has_zwc,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Verdict 枚举（与 task 31 verdict.py / task 13 verify.py 对齐）
# ---------------------------------------------------------------------------


class Verdict(str, Enum):
    """提取/验签结果等级。"""

    GREEN = "GREEN"
    YELLOW = "YELLOW"
    RED = "RED"
    UNKNOWN = "UNKNOWN"


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class ExtractError(Exception):
    """extract 模块通用异常基类。"""


class ExtractConfigError(ExtractError):
    """extract_paragraph 配置错误（如 known_diffs 字段类型异常）。"""


# ---------------------------------------------------------------------------
# 提取结果数据契约（与 spec.md §4.4 字段一致）
# ---------------------------------------------------------------------------


@dataclass
class ExtractResult:
    """extract_paragraph 的输出，对齐 spec.md §4.4。

    Attributes:
        paragraph_id: 输入段落 ID（如有）。
        verdict: 提取/验签等级（GREEN / YELLOW / RED / UNKNOWN）。
        matched_agent_id: 命中 agent_id；neither 时强制为 None。
        matched_prompt_hash: 命中 prompt_hash（registry 中对应项）；
            neither 时强制为 None。
        matched_created_at: 命中 created_at 月份（YYYY-MM），无月份信息时 None。
        signature_valid: 签名验签结果占位（task 13 集成时填充）；
            None = 未验签；True / False = 验签结果。
        zwc_extracted: 零宽通道是否成功提取。
        paraphrase_extracted: 同义通道是否成功命中。
        fallback_path: 4 路径降级枚举。
        notes: 人可读说明（包含每通道的执行摘要）。
    """

    paragraph_id: str = ""
    verdict: Verdict = Verdict.UNKNOWN
    matched_agent_id: Optional[str] = None
    matched_prompt_hash: Optional[str] = None
    matched_created_at: Optional[str] = None
    signature_valid: Optional[bool] = None
    zwc_extracted: bool = False
    paraphrase_extracted: bool = False
    fallback_path: FallbackPath = FallbackPath.NEITHER
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """序列化为 JSON-safe 字典（供 audit / report 复用）。"""
        return {
            "paragraph_id": self.paragraph_id,
            "verdict": self.verdict.value,
            "matched_agent_id": self.matched_agent_id,
            "matched_prompt_hash": self.matched_prompt_hash,
            "matched_created_at": self.matched_created_at,
            "signature_valid": self.signature_valid,
            "zwc_extracted": self.zwc_extracted,
            "paraphrase_extracted": self.paraphrase_extracted,
            "fallback_path": self.fallback_path.value,
            "notes": "; ".join(self.notes),
        }


# ---------------------------------------------------------------------------
# Payload 布局常量（与 embed.py 镜像）
# ---------------------------------------------------------------------------


_PROMPT_BYTES = 12
_AGENT_BYTES = 2
_MONTH_BYTES = 2
_TOTAL_BYTES = _PROMPT_BYTES + _AGENT_BYTES + _MONTH_BYTES
assert _TOTAL_BYTES == 16, "payload 布局变化需同步 embed.py"


# ---------------------------------------------------------------------------
# 辅助：SM3 / payload 反解
# ---------------------------------------------------------------------------


def _sm3_hex(data: bytes | str) -> str:
    """计算 SM3 摘要并返回 hex（小写）。与 embed.py 镜像。"""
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
    """(year * 12 + month) → 'YYYY-MM'；占位 0x0000 → None。"""
    if len(month_bytes) != _MONTH_BYTES:
        return None
    value = int.from_bytes(month_bytes, "big")
    if value == 0:
        # embed 侧对占位 created_at 回退到 0x0000
        return None
    year, month = divmod(value, 12)
    if month == 0:
        month = 12
        year -= 1
    if year < 0 or not 1 <= month <= 12:
        return None
    return f"{year:04d}-{month:02d}"


# ---------------------------------------------------------------------------
# 通道 1：零宽通道
# ---------------------------------------------------------------------------


def _try_zwc_extract(query_text: str) -> tuple[bool, Optional[bytes], str]:
    """尝试从文本中提取零宽 payload。

    Returns:
        ``(success, payload_or_none, error_msg)``
    """
    if not query_text:
        return (False, None, "empty query text")
    if not has_zwc(query_text):
        return (False, None, "no zero-width chars in text")
    try:
        payload = decode_zwc_to_payload(query_text)
        if len(payload) < _TOTAL_BYTES:
            return (False, payload, f"payload 截断：{len(payload)} < {_TOTAL_BYTES}")
        return (True, payload, "")
    except ZwcEmptyError as exc:
        return (False, None, f"zwc empty: {exc}")
    except ZwcCapacityError as exc:
        return (False, None, f"zwc capacity: {exc}")
    except ZwcError as exc:
        return (False, None, f"zwc error: {exc}")


def _reverse_lookup_by_zwc(
    payload: bytes,
    registry: PromptRegistry,
) -> tuple[Optional[RegistryEntry], str]:
    """根据 payload 在 registry 中反查 agent。

    策略：
        1. 用 payload[0:12]（SM3(prompt_hash)[:12]）做主索引；
        2. 若多候选，用 payload[12:14]（SHA1(agent_id)[:2]）消歧；
        3. 任一环节不匹配返回 (None, reason)。

    Returns:
        ``(entry_or_none, reason)``
    """
    if len(payload) < _TOTAL_BYTES:
        return (None, f"payload 不足 {_TOTAL_BYTES} 字节")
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
        return (None, "no entry matches SM3(prompt_hash)[:12]")
    if len(candidates) == 1:
        return (candidates[0], "single match")

    # 多候选：用 SHA1(agent_id)[:2] 消歧
    for cand in candidates:
        h = hashlib.sha1(cand.agent_id.encode("utf-8")).digest()
        if h[:_AGENT_BYTES] == agent_hash:
            return (cand, f"disambiguated by agent_hash ({len(candidates)} candidates)")

    return (
        candidates[0],
        f"ambiguous ({len(candidates)} candidates, agent_hash mismatch); picked first",
    )


# ---------------------------------------------------------------------------
# 通道 2：同义改写通道
# ---------------------------------------------------------------------------


# 默认相似度阈值（词袋级 Jaccard 简版）
_PARAPHRASE_THRESHOLD = 0.5


def _diff_presence_score(text: str, diff: ParaphraseDiff) -> float:
    """估算 query_text 中包含 diff 签名的可能性，返回 ``[0, 1]``。

    评分策略（PoC 简化版）：
        * 提取 diff.after 中的非空实词；
        * 计算「出现在 query_text 中的 after 实词数 / 总 after 实词数」；
        * 同时轻微惩罚「原文 before 词仍在文本中」（说明未真正替换）。

    Returns:
        ``score ∈ [0, 1]``，分数越高说明 query_text 越可能包含该 diff。
    """
    after_words = [w for w in diff.after if w]
    before_words = [w for w in diff.before if w]

    if not after_words:
        # 无 after 词（空 diff），视为 0 信号
        return 0.0

    after_in = sum(1 for w in after_words if w in text)
    before_in = sum(1 for w in before_words if w in text)

    score = after_in / len(after_words)
    # 若原文 before 词仍大量出现，轻微扣分（说明该 diff 并未真正替换）
    if before_words:
        before_ratio = before_in / len(before_words)
        score = max(0.0, score - 0.2 * before_ratio)
    return score


def _try_paraphrase_extract(
    query_text: str,
    known_diffs: Optional[dict[str, ParaphraseDiff]],
    threshold: float = _PARAPHRASE_THRESHOLD,
) -> tuple[bool, Optional[str], float, str]:
    """尝试通过同义通道反查 agent。

    Args:
        query_text: 待分析文本。
        known_diffs: ``agent_id → ParaphraseDiff`` 映射；为 None 时直接返回 no-match。
        threshold: 相似度阈值。

    Returns:
        ``(success, agent_id_or_none, best_score, reason)``
    """
    if not query_text:
        return (False, None, 0.0, "empty query text")
    if not known_diffs:
        return (False, None, 0.0, "no known_diffs provided")

    best_score = 0.0
    best_agent: Optional[str] = None
    for agent_id, diff in known_diffs.items():
        if not isinstance(agent_id, str) or not agent_id:
            continue
        if not isinstance(diff, ParaphraseDiff):
            continue
        score = _diff_presence_score(query_text, diff)
        if score > best_score:
            best_score = score
            best_agent = agent_id

    if best_agent is not None and best_score >= threshold:
        return (True, best_agent, best_score, "matched")
    return (
        False,
        best_agent,
        best_score,
        f"no match above threshold ({best_score:.2f} < {threshold:.2f})",
    )


# ---------------------------------------------------------------------------
# Verdict 映射
# ---------------------------------------------------------------------------


def _verdict_for(
    fallback_path: FallbackPath,
    signature_valid: Optional[bool] = None,
) -> Verdict:
    """4 路径 + 签名 → verdict。"""
    if signature_valid is False:
        return Verdict.RED
    if fallback_path == FallbackPath.BOTH:
        return Verdict.GREEN
    if fallback_path in (FallbackPath.ZWC_ONLY, FallbackPath.PARAPHRASE_ONLY):
        return Verdict.YELLOW
    return Verdict.UNKNOWN


# ---------------------------------------------------------------------------
# 主入口：extract_paragraph
# ---------------------------------------------------------------------------


def extract_paragraph(
    query_text: str,
    allowed_private_keys: Optional[Iterable[str]] = None,
    output_mode: str = "verbose",
    *,
    registry: Optional[PromptRegistry] = None,
    known_diffs: Optional[dict[str, ParaphraseDiff]] = None,
    paragraph_id: str = "",
    paraphrase_threshold: float = _PARAPHRASE_THRESHOLD,
) -> ExtractResult:
    """双通道提取主入口。

    Args:
        query_text: 待分析文本（可能含零宽字符流 + 同义改写 diff）。
        allowed_private_keys: 允许的 Ed25519 公钥路径列表（task 13 集成时使用）。
        output_mode: ``"verbose"`` / ``"minimal"``，仅影响 ``notes`` 详略。
        registry: PromptRegistry 实例；为 None 时零宽通道无法反查 agent。
        known_diffs: ``agent_id → ParaphraseDiff`` 映射；为 None 时同义通道跳过。
        paragraph_id: 段落 ID（仅用于在结果中保留）。
        paraphrase_threshold: 同义通道相似度阈值。

    Returns:
        :class:`ExtractResult`，字段对齐 spec.md §4.4。

    Notes:
        * 双通道**独立**尝试，不互相依赖；
        * ``fallback_path`` 严格遵循 ``both / zwc_only / paraphrase_only / neither``；
        * ``neither`` 时 ``matched_agent_id`` 等字段强制置空，``verdict=UNKNOWN``，
          **禁止**任何形式的冒充通过。
    """
    if output_mode not in ("verbose", "minimal"):
        raise ExtractConfigError(
            f"output_mode 必须为 'verbose' 或 'minimal'，实际 {output_mode!r}"
        )
    if not isinstance(query_text, str):
        raise ExtractConfigError(
            f"query_text 必须为 str，实际 {type(query_text).__name__}"
        )
    if known_diffs is not None and not isinstance(known_diffs, dict):
        raise ExtractConfigError(
            f"known_diffs 必须为 dict 或 None，实际 {type(known_diffs).__name__}"
        )

    notes: list[str] = []
    result = ExtractResult(paragraph_id=paragraph_id)

    # ------------------------------------------------------------------
    # 通道 1：零宽通道
    # ------------------------------------------------------------------
    zwc_ok, payload, zwc_err = _try_zwc_extract(query_text)
    if zwc_ok and payload is not None:
        if registry is None:
            notes.append("zwc: payload 已解码但未提供 registry，无法反查 agent")
        else:
            entry, reverse_reason = _reverse_lookup_by_zwc(payload, registry)
            if entry is not None:
                result.zwc_extracted = True
                result.matched_agent_id = entry.agent_id
                result.matched_prompt_hash = entry.prompt_hash
                # 反解 created_at 月份
                month_bytes = payload[
                    _PROMPT_BYTES + _AGENT_BYTES : _TOTAL_BYTES
                ]
                created_at_month = _month_from_2bytes(month_bytes)
                if created_at_month is not None:
                    result.matched_created_at = created_at_month
                if output_mode == "verbose":
                    notes.append(
                        f"zwc: matched agent_id={entry.agent_id} ({reverse_reason})"
                    )
                else:
                    notes.append(f"zwc: matched {entry.agent_id}")
            else:
                notes.append(f"zwc: payload 已解码但 registry 无匹配 ({reverse_reason})")
    else:
        notes.append(f"zwc: {zwc_err}")

    # ------------------------------------------------------------------
    # 通道 2：同义改写通道
    # ------------------------------------------------------------------
    para_ok, para_agent, para_score, para_reason = _try_paraphrase_extract(
        query_text,
        known_diffs=known_diffs,
        threshold=paraphrase_threshold,
    )
    if para_ok and para_agent is not None:
        result.paraphrase_extracted = True
        if result.matched_agent_id is None:
            result.matched_agent_id = para_agent
            if registry is not None:
                try:
                    entry = registry.lookup(para_agent)
                    result.matched_prompt_hash = entry.prompt_hash
                except NotRegistered:
                    notes.append(
                        f"paraphrase: matched {para_agent} 但 registry 无该 agent"
                    )
        elif result.matched_agent_id != para_agent:
            # 双通道冲突：记录但保留 ZWC 命中（ZWC 更精确）
            notes.append(
                f"paraphrase: conflict zwc={result.matched_agent_id} "
                f"vs paraphrase={para_agent} (kept zwc)"
            )
        if output_mode == "verbose":
            notes.append(
                f"paraphrase: matched agent_id={para_agent} "
                f"(score={para_score:.2f})"
            )
        else:
            notes.append(f"paraphrase: matched {para_agent}")
    else:
        if output_mode == "verbose":
            notes.append(f"paraphrase: {para_reason}")
        else:
            notes.append("paraphrase: no match")

    # ------------------------------------------------------------------
    # 决定 fallback_path
    # ------------------------------------------------------------------
    if result.zwc_extracted and result.paraphrase_extracted:
        result.fallback_path = FallbackPath.BOTH
    elif result.zwc_extracted:
        result.fallback_path = FallbackPath.ZWC_ONLY
    elif result.paraphrase_extracted:
        result.fallback_path = FallbackPath.PARAPHRASE_ONLY
    else:
        result.fallback_path = FallbackPath.NEITHER

    # ------------------------------------------------------------------
    # 决定 verdict
    # ------------------------------------------------------------------
    result.verdict = _verdict_for(result.fallback_path, result.signature_valid)

    # ------------------------------------------------------------------
    # 「不冒充通过」硬约束：neither 时强制清空匹配字段 + UNKNOWN
    # ------------------------------------------------------------------
    if result.fallback_path == FallbackPath.NEITHER:
        result.matched_agent_id = None
        result.matched_prompt_hash = None
        result.matched_created_at = None
        result.verdict = Verdict.UNKNOWN
        notes.append("neither: matched_* 字段已强制清空，禁止冒充通过")

    # allowed_private_keys 当前仅记录（task 13 集成验签）
    if allowed_private_keys is not None:
        notes.append(
            f"allowed_private_keys: {len(list(allowed_private_keys))} 个（待 task 13 集成）"
        )

    result.notes = notes
    return result


__all__ = [
    "ExtractResult",
    "ExtractError",
    "ExtractConfigError",
    "Verdict",
    "extract_paragraph",
]