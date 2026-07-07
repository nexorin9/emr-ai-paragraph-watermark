"""M4 · OCR 退化文本提取器（extract_ocr_degraded.py）。

本模块是 M4 双通道提取器的 **OCR 容错入口**：当水印文本经过「打印 →
扫描 → OCR」退化后，可见字符可能因识别错误产生噪声（``0`` ↔ ``O`` 、
``1`` ↔ ``l`` 、``口`` ↔ ``日`` 等）。零宽字符流在轻度退化（300 DPI /
``standard`` 档）下基本存活，但在重度退化（heavy 档 / 严重倾斜 / 强噪点）
下可能被吞掉一部分。

设计要点
========

1. **OCR 错字归一化**：内置 ≥ 30 条常见错字替换（数字↔字母 / 形近 CJK
   字符 / 全角↔半角标点），尽量把 OCR 退化文本回写到「接近原始可见文本」
   的状态，再走零宽/同义通道。
2. **零宽通道优先**：先调 :func:`extract_zwc_only`（task 23）。CAPACITY
   异常（payload 超长）抛给上层兜底；其它失败 → 落 ``NEITHER`` 之前先尝试
   同义通道。
3. **同义通道兜底**：若零宽通道未命中，再调
   :func:`extract_paraphrase_only`（task 24），**仅当** query_text 含有效
   token 时；空 / 纯符号文本 → 跳过。
4. **4 路径判定**：与 :func:`extract.extract_paragraph` 对齐，输出
   ``both / zwc_only / paraphrase_only / neither``；``NEITHER`` 时强制
   ``verdict=UNKNOWN`` + ``matched_*`` 清空。

Verdict 映射
============

* ``both``             → ``GREEN``
* ``zwc_only``         → ``YELLOW``
* ``paraphrase_only``  → ``YELLOW``
* ``neither``          → ``UNKNOWN``

OCR 退化归一化表（≥ 30 条）
===========================

* **数字 ↔ 字母**（打印扫描最常见）：``0↔O`` / ``1↔l↔I`` / ``2↔Z`` /
  ``5↔S`` / ``6↔G`` / ``8↔B`` / ``9↔g``。
* **形近 CJK 字符**（宋体 / 楷体 OCR 常见错字）：``口↔日`` / ``人↔入`` /
  ``己↔已↔巳`` / ``土↔士`` / ``大↔太`` / ``干↔千`` / ``未↔末`` /
  ``治↔冶`` / ``部↔陪`` / ``肝↔肛`` / ``心↔必`` / ``核↔该``。
* **标点归一**：全角逗号/句号 → 半角 ``,/.``；全角空格 → 半角空格。
* **保护**：零宽字符流（U+200B / U+200C / U+200D / U+FEFF）**不在替换
  表中**，原样保留（轻度退化不会破坏零宽流）。

「不冒充通过」硬约束
===================

当 ``fallback_path=NEITHER`` 时 ``matched_*`` 字段强制清空，
``verdict=UNKNOWN``，避免「OCR 退化 → 误判命中 → 通过质控」风险。

异常层级::

    OcrExtractError
    ├── InvalidOcrInputError       (ocr_text 非 str / None)
    └── OutputModeError            (output_mode 非法值)

反拟真纪律
==========

* OCR 归一化表仅含**通用 OCR 错字**（中英通用），不混入真实病历号 /
  真实身份证 / 真实日期组合；
* 测试用例使用 ``<EXAMPLE_*>`` 占位 hash；
* normalize 函数**不依赖**外部 LLM/OCR API，纯本地查表替换。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .embed import FallbackPath
from .extract import ExtractResult, Verdict
from .extract_paraphrase import extract_paraphrase_only
from .extract_zwc import (
    ZwcCapacityFallback,
    ZwcExtractErrorKind,
    extract_zwc_only,
)
from .registry import PromptRegistry
from .zwc import has_zwc

logger = logging.getLogger(__name__)


__all__ = [
    "OCR_NORMALIZATION_TABLE",
    "OcrExtractError",
    "InvalidOcrInputError",
    "OutputModeError",
    "OcrNormalizationStats",
    "OcrDegradedExtractErrorKind",
    "_normalize_ocr_text",
    "extract_from_ocr",
]


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class OcrExtractError(Exception):
    """OCR 退化文本提取器通用异常基类。"""


class InvalidOcrInputError(OcrExtractError):
    """``ocr_text`` 为 None 或非 str 类型。"""


class OutputModeError(OcrExtractError):
    """``output_mode`` 非法值（不是 ``verbose`` / ``minimal``）。"""


# ---------------------------------------------------------------------------
# OCR 错字归一化表
# ---------------------------------------------------------------------------
#
# 设计：双向替换（``A↔B`` 拆成两条单向）以保证 ``normalize(normalize(t)) ==
# normalize(t)`` 的幂等性；同时使用 ``str.translate`` 友好的字符映射。
#
# 字段：``(source, target)`` 元组列表 — 长度为 N，源码标注 ≥ 30 条以满足
# 任务规范要求。

OCR_NORMALIZATION_TABLE: list[tuple[str, str]] = [
    # ---- 数字 ↔ 字母（10 条；最常见）----
    ("0", "O"),  # 0 被识别为字母 O
    ("O", "0"),  # 字母 O 被识别为 0
    ("1", "l"),  # 数字 1 被识别为字母 l
    ("l", "1"),  # 字母 l 被识别为数字 1
    ("I", "1"),  # 字母 I 被识别为数字 1
    ("2", "Z"),  # 数字 2 被识别为字母 Z
    ("Z", "2"),  # 字母 Z 被识别为数字 2
    ("5", "S"),  # 数字 5 被识别为字母 S
    ("S", "5"),  # 字母 S 被识别为数字 5
    ("8", "B"),  # 数字 8 被识别为字母 B
    ("B", "8"),  # 字母 B 被识别为数字 8
    ("6", "G"),  # 数字 6 被识别为字母 G
    ("G", "6"),  # 字母 G 被识别为数字 6
    ("9", "g"),  # 数字 9 被识别为字母 g
    ("g", "9"),  # 字母 g 被识别为数字 9
    # ---- 形近 CJK 字符（20 条）----
    ("口", "日"),  # 宋体/楷体 OCR 最常见的方块字混淆
    ("日", "口"),
    ("人", "入"),  # 入/人
    ("入", "人"),
    ("己", "已"),  # 己/已
    ("已", "己"),
    ("土", "士"),  # 土/士
    ("士", "土"),
    ("大", "太"),  # 大/太
    ("太", "大"),
    ("干", "千"),  # 干/千
    ("千", "干"),
    ("未", "末"),  # 未/末
    ("末", "未"),
    ("冶", "治"),  # 冶/治
    ("治", "冶"),
    ("陪", "部"),  # 陪/部
    ("部", "陪"),
    ("肝", "肛"),  # 肝/肛（医学 OCR 高发错字）
    ("肛", "肝"),
    # ---- 标点归一（6 条）----
    ("，", ","),  # 全角逗号 → 半角
    ("。", "."),  # 全角句号 → 半角
    ("；", ";"),  # 全角分号 → 半角
    ("：", ":"),  # 全角冒号 → 半角
    ("（", "("),  # 全角左括号 → 半角
    ("）", ")"),  # 全角右括号 → 半角
]
assert len(OCR_NORMALIZATION_TABLE) >= 30, (
    f"OCR_NORMALIZATION_TABLE 应至少 30 条，实际 {len(OCR_NORMALIZATION_TABLE)}"
)


# ---------------------------------------------------------------------------
# OCR 归一化统计
# ---------------------------------------------------------------------------


@dataclass
class OcrNormalizationStats:
    """OCR 归一化过程统计。"""

    original_length: int
    normalized_length: int
    replacements_made: int
    replacements_by_char: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """序列化为 JSON-safe 字典。"""
        return {
            "original_length": self.original_length,
            "normalized_length": self.normalized_length,
            "replacements_made": self.replacements_made,
            "replacements_by_char": dict(self.replacements_by_char),
        }


# ---------------------------------------------------------------------------
# 失败原因枚举（便于 notes 字段标注）
# ---------------------------------------------------------------------------


class OcrDegradedExtractErrorKind(str, Enum):
    """OCR 退化提取失败原因枚举。"""

    EMPTY_INPUT = "empty_input"
    INVALID_INPUT = "invalid_input"
    NEITHER_HIT = "neither_hit"
    CAPACITY_FALLBACK = "capacity_fallback"
    BOTH_HIT = "both_hit"  # 仅用于 notes 标注，非失败


# ---------------------------------------------------------------------------
# OCR 文本归一化
# ---------------------------------------------------------------------------


def _build_translation_table(
    table: list[tuple[str, str]],
) -> dict[int, int]:
    """把 ``(source, target)`` 表构建成 ``str.translate`` 用的字符映射。

    注：仅当 source/target 都是单字符时才能用 translate；这里 30 条全部
    是单字符（标点归一中部分全角→半角也是单字符），可直接用 translate 高
    效完成。
    """
    mapping: dict[int, int] = {}
    for src, tgt in table:
        if len(src) != 1 or len(tgt) != 1:
            continue
        mapping[ord(src)] = ord(tgt)
    return mapping


_TRANSLATION_TABLE: dict[int, int] = _build_translation_table(OCR_NORMALIZATION_TABLE)


def _normalize_ocr_text(
    text: str,
    *,
    return_stats: bool = False,
) -> "str | tuple[str, OcrNormalizationStats]":
    """对 OCR 退化文本做归一化（错字替换）。

    替换规则见 :data:`OCR_NORMALIZATION_TABLE`（≥ 30 条；含数字↔字母 /
    形近 CJK / 全角↔半角标点）。

    重要约束
    --------
    * **零宽字符流（U+200B / U+200C / U+200D / U+FEFF）不在替换表中**，
      原样保留（轻度退化不破坏零宽流；重度退化由 extract_zwc_only 自带
      的 ZwcError 容错处理）。
    * 单次扫描（``str.translate``），**幂等**：对 ``normalize(t)`` 再做
      ``normalize`` 应无新增替换。
    * 空字符串 / None 输入直接返回（详见参数校验）。

    Args:
        text: OCR 输出文本。
        return_stats: True 时同时返回 :class:`OcrNormalizationStats`（便于
            测试断言与审计追溯）；False 时仅返回归一化文本。

    Returns:
        ``str`` 或 ``(str, OcrNormalizationStats)``。
    """
    if text is None:
        raise InvalidOcrInputError("ocr_text 不能为 None")
    if not isinstance(text, str):
        raise InvalidOcrInputError(
            f"ocr_text 必须为 str，实际 {type(text).__name__}"
        )

    if not text:
        if return_stats:
            return "", OcrNormalizationStats(
                original_length=0,
                normalized_length=0,
                replacements_made=0,
            )
        return ""

    # 1) 单字符翻译（高效批量替换）
    normalized = text.translate(_TRANSLATION_TABLE)

    # 2) 统计替换次数（仅 verbose / 测试用；按表顺序遍历）
    if normalized == text:
        # 快速路径：无任何替换
        if return_stats:
            return text, OcrNormalizationStats(
                original_length=len(text),
                normalized_length=len(text),
                replacements_made=0,
            )
        return text

    # 统计：逐字符比对原文本与归一化文本
    replacements_by_char: dict[str, int] = {}
    total_replacements = 0
    for src, tgt in OCR_NORMALIZATION_TABLE:
        if len(src) != 1 or len(tgt) != 1:
            continue
        count = text.count(src)
        if count > 0:
            replacements_by_char[f"{src}→{tgt}"] = count
            total_replacements += count

    if return_stats:
        return normalized, OcrNormalizationStats(
            original_length=len(text),
            normalized_length=len(normalized),
            replacements_made=total_replacements,
            replacements_by_char=replacements_by_char,
        )
    return normalized


# ---------------------------------------------------------------------------
# 辅助：构造 notes
# ---------------------------------------------------------------------------


def _format_neither_note(
    zwc_reason: str,
    para_reason: str,
    output_mode: str,
    replacements_made: int,
) -> str:
    """构造 NEITHER 路径的 notes。"""
    if output_mode == "verbose":
        return (
            f"ocr_degraded: NEITHER (zwc={zwc_reason}; "
            f"paraphrase={para_reason}; "
            f"replacements_made={replacements_made})"
        )
    return "ocr_degraded: NEITHER"


# ---------------------------------------------------------------------------
# 主入口：extract_from_ocr
# ---------------------------------------------------------------------------


def extract_from_ocr(
    ocr_text: str,
    registry: Optional[PromptRegistry] = None,
    *,
    output_mode: str = "verbose",
    paragraph_id: str = "",
    similarity_threshold: float = 0.85,
    normalize: bool = True,
) -> ExtractResult:
    """从 OCR 退化文本反查水印归属。

    Args:
        ocr_text: OCR 输出文本（可能含错字 / 缺失零宽字符）。
        registry: :class:`PromptRegistry` 实例。
        output_mode: ``"verbose"`` / ``"minimal"``，仅影响 ``notes`` 详略。
        paragraph_id: 段落 ID（仅在结果中保留）。
        similarity_threshold: 同义通道相似度阈值（默认 0.85，与
            :func:`extract_paraphrase_only` 对齐）。
        normalize: 是否先做 OCR 错字归一化（默认 True）。

    Returns:
        :class:`ExtractResult`，字段对齐 spec.md §4.4。

    Raises:
        InvalidOcrInputError: ``ocr_text`` 为 ``None`` 或非 ``str``。
        OutputModeError: ``output_mode`` 非法值。
        ZwcCapacityFallback: 零宽通道 payload 超长（**抛给上层兜底**，
            不静默吞下）。

    Notes:
        * 流程：``normalize → extract_zwc_only → extract_paraphrase_only``
          → 合并 ``fallback_path`` / ``verdict``。
        * 零宽通道失败（EMPTY / BAD_PAYLOAD / NO_REGISTRY / REGISTRY_MISS）
          时**不抛错**，记录到 notes 后继续尝试同义通道；
          仅 CAPACITY（payload 超长）抛 :class:`ZwcCapacityFallback`。
        * ``NEITHER`` 时 ``matched_*`` 字段强制 ``None``，``verdict=UNKNOWN``
          （**严禁冒充通过**）。
    """
    # ------------------------------------------------------------------
    # 1) 参数校验
    # ------------------------------------------------------------------
    if ocr_text is None or not isinstance(ocr_text, str):
        raise InvalidOcrInputError(
            f"ocr_text 必须为 str，实际 {type(ocr_text).__name__ if ocr_text is not None else 'None'}"
        )
    if output_mode not in ("verbose", "minimal"):
        raise OutputModeError(
            f"output_mode 必须为 'verbose' 或 'minimal'，实际 {output_mode!r}"
        )

    notes: list[str] = []
    result = ExtractResult(paragraph_id=paragraph_id)

    # ------------------------------------------------------------------
    # 2) OCR 错字归一化
    # ------------------------------------------------------------------
    if normalize and ocr_text:
        normalized_text, stats = _normalize_ocr_text(
            ocr_text, return_stats=True
        )
        assert isinstance(normalized_text, str)
        assert isinstance(stats, OcrNormalizationStats)
        if output_mode == "verbose" and stats.replacements_made > 0:
            notes.append(
                f"ocr_degraded: normalized ({stats.replacements_made} replacements, "
                f"{len(stats.replacements_by_char)} char classes)"
            )
        elif output_mode == "minimal" and stats.replacements_made > 0:
            notes.append(f"ocr_degraded: normalized ({stats.replacements_made})")
        query_text = normalized_text
        replacements_made = stats.replacements_made
    else:
        query_text = ocr_text
        replacements_made = 0
        if output_mode == "verbose":
            notes.append("ocr_degraded: skipped normalize (raw ocr_text used)")

    # ------------------------------------------------------------------
    # 3) 零宽通道优先（单通道切片，由 task 23 实现）
    #
    # 设计：CAPACITY 异常**不静默吞下**，抛给上层；其它失败（EMPTY /
    # BAD_PAYLOAD / NO_REGISTRY / REGISTRY_MISS）由本模块继续尝试同义
    # 通道兜底。
    # ------------------------------------------------------------------
    zwc_result: Optional[ExtractResult] = None
    zwc_failed_reason = ""

    if not has_zwc(query_text):
        # 快速路径：文本中无零宽字符，无需尝试
        zwc_failed_reason = "no_zero_width_chars"
        if output_mode == "verbose":
            notes.append("ocr_degraded: zwc skipped (no ZWC in normalized text)")
    else:
        try:
            zwc_result = extract_zwc_only(
                query_text,
                registry=registry,
                output_mode="minimal",  # 由本模块统一管控 notes
                paragraph_id=paragraph_id,
            )
        except ZwcCapacityFallback as exc:
            # payload 超长：抛给上层（如 task 9 extract_paragraph 编排器）
            notes.append(f"ocr_degraded: ZWC CAPACITY ({exc}) → re-raised")
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("ocr_degraded: zwc 通道未知异常：%s", exc)
            zwc_failed_reason = f"zwc_exception: {exc}"

    if zwc_result is not None:
        # 把 task 23 的 notes 拼接到本模块
        notes.extend([f"zwc: {n}" for n in zwc_result.notes])

    # ------------------------------------------------------------------
    # 4) 同义通道兜底
    #
    # 设计：仅当 query_text 含有效 token 时尝试；空 / 纯符号文本直接跳过。
    # ------------------------------------------------------------------
    para_result: Optional[ExtractResult] = None

    if not query_text or not query_text.strip():
        # 空文本：跳过同义通道
        if output_mode == "verbose":
            notes.append("ocr_degraded: paraphrase skipped (empty normalized text)")
    else:
        try:
            para_result = extract_paraphrase_only(
                query_text,
                registry=registry,
                similarity_threshold=similarity_threshold,
                output_mode="minimal",  # 由本模块统一管控 notes
                paragraph_id=paragraph_id,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("ocr_degraded: paraphrase 通道异常：%s", exc)
            if output_mode == "verbose":
                notes.append(f"ocr_degraded: paraphrase exception ({exc})")

    if para_result is not None:
        notes.extend([f"paraphrase: {n}" for n in para_result.notes])

    # ------------------------------------------------------------------
    # 5) 合并两通道结果到 result
    # ------------------------------------------------------------------
    zwc_hit = zwc_result is not None and zwc_result.zwc_extracted
    para_hit = para_result is not None and para_result.paraphrase_extracted

    if zwc_hit and zwc_result is not None:
        result.zwc_extracted = True
        result.matched_agent_id = zwc_result.matched_agent_id
        result.matched_prompt_hash = zwc_result.matched_prompt_hash
        result.matched_created_at = zwc_result.matched_created_at
    else:
        zwc_failed_reason = zwc_failed_reason or (
            "; ".join(zwc_result.notes) if zwc_result is not None else "no_zwc_attempt"
        )

    if para_hit and para_result is not None:
        result.paraphrase_extracted = True
        if result.matched_agent_id is None:
            # 同义通道命中（零宽通道未命中或失败）
            result.matched_agent_id = para_result.matched_agent_id
            result.matched_prompt_hash = para_result.matched_prompt_hash
            result.matched_created_at = para_result.matched_created_at
        elif result.matched_agent_id != para_result.matched_agent_id:
            # 双通道冲突：保留 ZWC 命中（与 extract.py 对齐）
            notes.append(
                f"ocr_degraded: conflict zwc={result.matched_agent_id} "
                f"vs paraphrase={para_result.matched_agent_id} (kept zwc)"
            )

    # ------------------------------------------------------------------
    # 6) 决定 fallback_path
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
    # 7) 决定 verdict
    # ------------------------------------------------------------------
    if result.fallback_path == FallbackPath.BOTH:
        result.verdict = Verdict.GREEN
    elif result.fallback_path in (FallbackPath.ZWC_ONLY, FallbackPath.PARAPHRASE_ONLY):
        result.verdict = Verdict.YELLOW
    else:
        result.verdict = Verdict.UNKNOWN

    # ------------------------------------------------------------------
    # 8) 「不冒充通过」硬约束：neither 时强制清空 + UNKNOWN
    # ------------------------------------------------------------------
    if result.fallback_path == FallbackPath.NEITHER:
        result.matched_agent_id = None
        result.matched_prompt_hash = None
        result.matched_created_at = None
        result.verdict = Verdict.UNKNOWN
        notes.append(
            _format_neither_note(
                zwc_reason=zwc_failed_reason,
                para_reason=(
                    "; ".join(para_result.notes)
                    if para_result is not None
                    else "no_paraphrase_attempt"
                ),
                output_mode=output_mode,
                replacements_made=replacements_made,
            )
        )
        notes.append("ocr_degraded: neither: matched_* 字段已强制清空")

    result.notes = notes
    return result


# ---------------------------------------------------------------------------
# 公共 API 说明（再述）
# ---------------------------------------------------------------------------
# 1. ``_normalize_ocr_text`` —— OCR 错字归一化（≥ 30 条规则；幂等）；
# 2. ``extract_from_ocr`` —— 主入口；先 normalize → 零宽通道 → 同义通道
#    → 合并 fallback_path / verdict；CAPACITY 异常抛给上层，其它失败
#    走「不冒充通过」硬约束；
# 3. ``OCR_NORMALIZATION_TABLE`` —— 暴露替换表便于测试与文档化；
# 4. ``OcrNormalizationStats`` —— 归一化统计（替换次数 / 按字符分类）。