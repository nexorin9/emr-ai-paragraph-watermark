"""M4 · 同义改写通道独立提取器（extract_paraphrase.py）。

本模块是 M4 双通道提取器的「单通道切片」：**只走同义改写通道**，不调用
零宽通道。设计要点：

1. **职责单一**：仅从 ``query_text`` 中推断水印 diff 并在 registry 中反查
   agent_id / prompt_hash；不涉及 zwc 解码。
2. **不冒充通过硬约束**：
    * 命中 → ``verdict=YELLOW`` / ``fallback_path=PARAPHRASE_ONLY`` /
      ``paraphrase_extracted=True``。
    * 未命中 → ``verdict=UNKNOWN`` / ``fallback_path=PARAPHRASE_ONLY``
      （**fallback_path 保持 PARAPHRASE_ONLY 表达「通道尝试但未命中」**），
      ``paraphrase_extracted=False``，``matched_*`` 字段强制清空。
3. **VERDICT 映射**（与 task 23 extract_zwc_only / spec.md §4.4 对齐）：
    * 命中 → ``verdict=YELLOW`` / ``fallback_path=PARAPHRASE_ONLY``。
    * 未命中 / 失败 → ``verdict=UNKNOWN`` / ``fallback_path=PARAPHRASE_ONLY``。
4. **签名无关**：本模块不调用 Ed25519 验签，``signature_valid=None``。
5. **失败模式**：
    * ``NO_REGISTRY`` —— registry 未注入 → ``verdict=UNKNOWN`` /
      ``fallback_path=PARAPHRASE_ONLY``。
    * ``NO_DIFF_CANDIDATES`` —— registry 中无 diff 候选 → ``UNKNOWN``。
    * ``EMPTY_QUERY`` —— query_text 为空 / 无有效 token → ``UNKNOWN``。
6. **反查算法**：对每个候选 ``ParaphraseDiff``，将其 ``after`` 词集
   （**注意：仅 after 词，before 词不应出现在已改写文本中**）与
   ``query_text`` 分词结果求 **after-recall 相似度**：

       sim = |after ∩ query_tokens| / |after|

   取最高且 ≥ 阈值的候选作为命中。

   设计理由：paraphrase 通道的语义是「原文被改写为 after 词」；因此已
   嵌入的文本应**包含 after 词**且**不包含 before 词**。after-recall
   直接量化「after 词有多少在 query 中」，是 Jaccard 在「单边词集
   反查」场景下的自然投影——比对称 Jaccard 更贴合「是否被这个 agent
   改写」这一问句。与 task 18 ``compute_jaccard`` 互补：后者用于
   diff-vs-diff 比对，本模块用于 text-vs-diff 比对。

「不冒充通过」硬约束
===================

当 ``fallback_path=PARAPHRASE_ONLY`` 且 ``verdict=UNKNOWN`` 时，``matched_*``
字段强制置空（``None``）。即使 registry 中存在与 query 词集部分重合的
agent，也**不得**据此放行——未命中即 UNKNOWN。

异常层级::

    ParaphraseExtractError
    ├── InvalidThresholdError       (threshold 超出 [0, 1] 区间)
    └── (其它边界由 ValueError / TypeError 统一抛出)

反拟真纪律
==========

* 仅做「文本分词 → 词集 Jaccard」计算，不假设任何具体批号 / 效期 / 住院号；
* 测试中所有 prompt_hash 使用 64 字符小写 hex 占位（与
  ``data/registry.yaml`` 保持一致），不混入真实生产数据。
"""

from __future__ import annotations

import logging
import re
from enum import Enum
from typing import Optional

from .embed import FallbackPath
from .extract import ExtractResult, Verdict
from .paraphrase import ParaphraseDiff
from .registry import PromptRegistry

logger = logging.getLogger(__name__)


__all__ = [
    "InvalidThresholdError",
    "ParaphraseExtractError",
    "ParaphraseExtractErrorKind",
    "extract_paraphrase_only",
    "tokenize_query",
    "candidate_word_set",
    "candidate_after_set",
    "compute_query_similarity",
]


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class ParaphraseExtractError(Exception):
    """paraphrase 通道独立提取器异常基类。"""


class InvalidThresholdError(ParaphraseExtractError):
    """``similarity_threshold`` 超出 ``[0.0, 1.0]`` 区间。"""


# ---------------------------------------------------------------------------
# 失败原因枚举
# ---------------------------------------------------------------------------


class ParaphraseExtractErrorKind(str, Enum):
    """paraphrase 通道失败原因枚举（便于 ``notes`` 字段标注与上层路由）。"""

    NO_REGISTRY = "no_registry"  # 调用方未注入 registry
    EMPTY_QUERY = "empty_query"  # query_text 为空 / 无有效 token
    NO_DIFF_CANDIDATES = "no_diff_candidates"  # registry 中无 diff 候选
    ALL_BELOW_THRESHOLD = "all_below_threshold"  # 全部候选低于阈值


# ---------------------------------------------------------------------------
# 分词
# ---------------------------------------------------------------------------


# 中文 / 英文 / 数字 混合分词
#
# 设计：
#   * 连续 ASCII 字母 / 数字 → 1 token（如 "rug01" / "v1.7"）；
#   * 单个中文字符 → 1 token（与 ``regex 默认最短匹配`` 一致，避免
#     长句被吞成一个 token；character-level 也让 after 词召回更稳健）；
#   * 标点 / 空白 / 其它 unicode 字符被切分。
#
# 注：使用 ``re.UNICODE`` 是 Python 3 默认行为；中文字符范围 [一-鿿]
# 覆盖 CJK Unified Ideographs 基本平面（U+4E00 - U+9FFF），与
# task 3 / task 4 / task 23 等模块保持一致。
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[一-鿿]")


def tokenize_query(text: str) -> set[str]:
    """分词 → 去重 → set。

    支持：
        * 单个中文字符作为 1 个 token；
        * 连续 ASCII 字母 / 数字作为 1 个 token；
        * 标点 / 空白 / 其它 unicode 字符被切分。

    Args:
        text: 待分词文本。

    Returns:
        词集（去重 / 去空）。
    """
    if not text:
        return set()
    return set(_TOKEN_RE.findall(text))


# ---------------------------------------------------------------------------
# 候选词集
# ---------------------------------------------------------------------------


def candidate_word_set(candidate: ParaphraseDiff) -> set[str]:
    """提取 candidate 的全部词（``before ∪ after``），去空串 / 去重。

    主要用于辅助计算 / 调试 / 完整 Jaccard；本模块主反查算法仅用 ``after``
    词集（见 :func:`compute_query_similarity`）。

    Args:
        candidate: 候选 ``ParaphraseDiff``。

    Returns:
        词集；candidate 全空时为空 set。
    """
    words: set[str] = set()
    words.update(w for w in candidate.before if w)
    words.update(w for w in candidate.after if w)
    return words


def candidate_after_set(candidate: ParaphraseDiff) -> set[str]:
    """提取 candidate 的 ``after`` 词集（去空 / 去重），**与 query 同源分词**。

    设计要点：candidate.after 中的中文词（如 ``"病员"``）与
    :func:`tokenize_query` 的 character-level 中文分词口径不同（前者
    是 2-char 字符串，后者是单字符）。为了让 ``after ∩ query`` 比对口径
    一致，本函数对每个非空 after 词做**与 query 同源的分词**，再合并去重：

        ``"病员"`` → ``{"病", "员"}``

    词长 ≥ 1 的 ASCII 词（如 ``"rug01"``）原样保留（regex 同样会把它
    当作 1 token）。

    本模块主反查算法的核心输入——after 词应出现在已改写文本中。
    """
    after_tokens: set[str] = set()
    for word in candidate.after:
        if not word:
            continue
        after_tokens.update(tokenize_query(word))
    return after_tokens


# ---------------------------------------------------------------------------
# 相似度计算
# ---------------------------------------------------------------------------


def compute_query_similarity(
    query_text: str,
    candidate: ParaphraseDiff,
) -> float:
    """after-recall 相似度：query 词集中属于 ``after`` 词的比例。

    算法：
        1. ``query_tokens = tokenize_query(query_text)``；
        2. ``after_words = candidate_after_set(candidate)``；
        3. ``similarity = |after_words ∩ query_tokens| / |after_words|``；
        4. 任一为空集 → ``0.0``。

    Args:
        query_text: 待分析文本（已嵌入同义水印的可见文本）。
        candidate: 候选 ``ParaphraseDiff``。

    Returns:
        ``[0.0, 1.0]`` 区间的浮点相似度。
    """
    query_tokens = tokenize_query(query_text)
    after_words = candidate_after_set(candidate)
    if not query_tokens or not after_words:
        return 0.0
    intersection = after_words & query_tokens
    return len(intersection) / len(after_words)


# ---------------------------------------------------------------------------
# 辅助：构造命中说明
# ---------------------------------------------------------------------------


def _format_matched_note(
    agent_id: str,
    prompt_hash: str,
    similarity: float,
    output_mode: str,
) -> str:
    """构造命中时的 notes 字符串。"""
    if output_mode == "verbose":
        return (
            f"paraphrase_only: matched agent_id={agent_id} "
            f"prompt_hash={prompt_hash[:8]}… similarity={similarity:.4f}"
        )
    return f"paraphrase_only: matched {agent_id}"


def _format_miss_note(
    best_sim: float,
    threshold: float,
    total: int,
    output_mode: str,
) -> str:
    """构造未命中时的 notes 字符串。"""
    if output_mode == "verbose":
        return (
            f"paraphrase_only: ALL_BELOW_THRESHOLD "
            f"(best_sim={best_sim:.4f} < {threshold:.4f}, "
            f"scanned {total} candidate(s))"
        )
    return f"paraphrase_only: no match (best_sim={best_sim:.2f})"


# ---------------------------------------------------------------------------
# 主入口：extract_paraphrase_only
# ---------------------------------------------------------------------------


def extract_paraphrase_only(
    query_text: str,
    registry: Optional[PromptRegistry] = None,
    similarity_threshold: float = 0.85,
    output_mode: str = "verbose",
    *,
    paragraph_id: str = "",
) -> ExtractResult:
    """仅走同义改写通道的反查主入口。

    Args:
        query_text: 待分析文本（已嵌入同义水印的可见文本）。
        registry: :class:`PromptRegistry` 实例；为 ``None`` 时
            ``verdict=UNKNOWN``。
        similarity_threshold: 相似度阈值（``[0, 1]``），默认 ``0.85``。
        output_mode: ``"verbose"`` / ``"minimal"``，仅影响 ``notes`` 详略。
        paragraph_id: 段落 ID（仅在结果中保留，便于审计串联）。

    Returns:
        :class:`ExtractResult`，字段对齐 spec.md §4.4。

    Raises:
        InvalidThresholdError: ``similarity_threshold`` 超出 ``[0, 1]``。
        ValueError: ``output_mode`` 非法。
        TypeError: ``query_text`` 非 str。

    Notes:
        * 仅尝试 paraphrase 通道；不调用 zwc 解码；
        * 命中后 ``fallback_path=PARAPHRASE_ONLY`` /
          ``verdict=YELLOW`` / ``zwc_extracted=False`` /
          ``paraphrase_extracted=True`` / ``matched_*`` 完整填充；
        * 未命中 ``fallback_path`` 仍为 ``PARAPHRASE_ONLY``（表达「通道尝试
          但未命中」），``verdict=UNKNOWN``，``matched_*`` 字段强制置空
          （**严禁冒充通过**）；
        * ``signature_valid=None``（签名验证由 task 13/31 集成）；
        * 多候选时按「最高相似度」取第一个；并列时按 registry 字典序稳定
          （与 ``iter_diff_candidates`` 的输出顺序一致）。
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
    if not 0.0 <= similarity_threshold <= 1.0:
        raise InvalidThresholdError(
            f"similarity_threshold 必须在 [0.0, 1.0] 区间，实际 {similarity_threshold}"
        )

    # ------------------------------------------------------------------
    # 2) 默认值
    # ------------------------------------------------------------------
    notes: list[str] = []
    result = ExtractResult(paragraph_id=paragraph_id)
    # 单通道切片：fallback_path 锁定为 PARAPHRASE_ONLY（无论命中与否）
    result.fallback_path = FallbackPath.PARAPHRASE_ONLY
    result.zwc_extracted = False
    # verdict 默认 UNKNOWN（命中时再覆盖为 YELLOW）
    result.verdict = Verdict.UNKNOWN
    # 签名验证由 task 13/31 集成；本模块不验签
    result.signature_valid = None

    # ------------------------------------------------------------------
    # 3) 边界检查：query_text / registry / diff 候选
    # ------------------------------------------------------------------
    if not query_text or not query_text.strip():
        notes.append(
            f"paraphrase_only: {ParaphraseExtractErrorKind.EMPTY_QUERY.value}"
        )
        result.notes = notes
        return result

    if registry is None:
        notes.append(
            f"paraphrase_only: {ParaphraseExtractErrorKind.NO_REGISTRY.value}"
        )
        result.notes = notes
        return result

    if registry.diff_candidate_count() == 0:
        notes.append(
            f"paraphrase_only: {ParaphraseExtractErrorKind.NO_DIFF_CANDIDATES.value}"
        )
        result.notes = notes
        return result

    # ------------------------------------------------------------------
    # 4) 分词
    # ------------------------------------------------------------------
    query_tokens = tokenize_query(query_text)
    if not query_tokens:
        notes.append(
            f"paraphrase_only: {ParaphraseExtractErrorKind.EMPTY_QUERY.value} "
            "(无有效 token)"
        )
        result.notes = notes
        return result

    # ------------------------------------------------------------------
    # 5) 遍历候选，求最高相似度
    #
    # 设计：使用 ``registry.iter_diff_candidates()``，按 agent_id 字典序
    # 遍历；并列为同一 best_sim 时，**保留先出现者**（与字典序一致），保证
    # 多次调用结果稳定。
    # ------------------------------------------------------------------
    best_sim: float = -1.0
    best_agent_id: Optional[str] = None
    best_prompt_hash: Optional[str] = None
    total = 0

    for agent_id, prompt_hash, candidate in registry.iter_diff_candidates():
        total += 1
        sim = compute_query_similarity(query_text, candidate)
        if sim > best_sim:
            best_sim = sim
            best_agent_id = agent_id
            best_prompt_hash = prompt_hash

    if total == 0 or best_agent_id is None:
        # 防御性分支：上面已检查 diff_candidate_count == 0 时直接 return，
        # 此处仅在 race condition 下进入（PoC 暂不处理并发）
        notes.append("paraphrase_only: 无候选")
        result.notes = notes
        return result

    # ------------------------------------------------------------------
    # 6) 命中判定
    # ------------------------------------------------------------------
    if best_sim >= similarity_threshold and best_agent_id is not None:
        result.paraphrase_extracted = True
        result.matched_agent_id = best_agent_id
        result.matched_prompt_hash = best_prompt_hash
        result.verdict = Verdict.YELLOW
        notes.append(
            _format_matched_note(
                best_agent_id,
                best_prompt_hash or "",
                best_sim,
                output_mode,
            )
        )
    else:
        # 未命中：fallback_path 仍为 PARAPHRASE_ONLY（通道尝试但未命中），
        # verdict=UNKNOWN，matched_* 字段保持 None（不冒充通过）
        notes.append(
            _format_miss_note(
                best_sim,
                similarity_threshold,
                total,
                output_mode,
            )
        )

    result.notes = notes
    return result


# ---------------------------------------------------------------------------
# 公共 API 说明（再述）
# ---------------------------------------------------------------------------
# 1. ``extract_paraphrase_only`` —— 主入口，返回 ``ExtractResult``；
# 2. ``tokenize_query`` —— 暴露分词函数，便于其它模块复用与测试；
# 3. ``candidate_word_set`` —— 暴露候选词集函数，便于其它模块复用与测试；
# 4. ``compute_query_similarity`` —— 暴露相似度计算函数，便于参数化测试。
