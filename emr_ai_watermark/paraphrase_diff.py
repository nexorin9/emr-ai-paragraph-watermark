"""M1 · 同义改写 diff 双向重建 + 反查 prompt_hash 工具。

本模块负责 **同义改写通道的反查端**：从病程段落附带的 ``ParaphraseDiff``
（或其 JSON dict）重建 before→after 映射，并遍历 registry 中的候选 diff，
计算 Jaccard 相似度（>= 0.85 视为命中），反查出该 diff 对应的 prompt_hash /
agent_id。

设计要点
========

* **diff 双向重建** — ``reconstruct_from_diff`` 从 before/after 词列表拼接
  出原始草稿文本（近似）；当 ``diff.positions`` 完整时亦可还原位置偏移。
* **Jaccard 相似度** — ``compute_jaccard`` 将两个 diff 的 ``(before, after)``
  词对作为集合，按 ``|A ∩ B| / |A ∪ B|`` 计算；空集按 0.0 处理。
* **反查流程** — ``recover_prompt_hash_from_diff`` 遍历
  ``registry.iter_diff_candidates()``，对每条候选计算 Jaccard，找到
  ``>= threshold`` 的第一条返回 ``prompt_hash``；未命中返回 ``None``。
* **候选库解耦** — diff 候选由 ``PromptRegistry.register_diff_candidate``
  在嵌入时登记；本模块不直接依赖 registry.yaml schema。
* **命中结果** — 反查返回 ``RecoveryResult``，含 ``prompt_hash`` /
  ``agent_id`` / ``similarity`` / ``matched_index``，便于审计追溯。
* **diff 来源容错** — 入参同时支持 ``ParaphraseDiff`` 与其 JSON dict；
  二者通过 ``_coerce_diff`` 统一处理。

反拟真纪律
==========

模块内置示例 diff 来自占位 agent（如 ``agent-rug-check-v1.7`` 等），
不混入真实批号 / 效期 / 患者化名等生产数据。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Union

from .paraphrase import ParaphraseDiff
from .registry import PromptRegistry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class ParaphraseDiffError(Exception):
    """paraphrase_diff 模块通用异常基类。"""


class InvalidDiffPayloadError(ParaphraseDiffError):
    """diff 入参结构非法（既不是 ParaphraseDiff 也不是合法 JSON dict）。"""


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecoveryResult:
    """反查结果。

    Attributes:
        prompt_hash: 命中的 prompt SM3 hex；``None`` 表示未命中。
        agent_id: 命中的 agent_id；未命中时为空字符串。
        similarity: 与命中候选的 Jaccard 相似度；未命中为 0.0。
        matched_index: 在候选列表中的索引位置；未命中为 -1。
        notes: 人可读命中说明（含候选总数）。
    """

    prompt_hash: Optional[str]
    agent_id: str
    similarity: float
    matched_index: int
    notes: str = ""

    @property
    def is_hit(self) -> bool:
        """是否命中。"""
        return self.prompt_hash is not None


# ---------------------------------------------------------------------------
# 工具：diff 入参归一化
# ---------------------------------------------------------------------------


def _coerce_diff(diff: Union[ParaphraseDiff, dict, Any]) -> ParaphraseDiff:
    """把入参归一化为 ``ParaphraseDiff``。

    支持：
        * ``ParaphraseDiff`` 实例直接返回；
        * dict（来自 ``ParaphraseDiff.to_json()``）反序列化为 ``ParaphraseDiff``；
        * 其它类型抛 :class:`InvalidDiffPayloadError`。
    """
    if isinstance(diff, ParaphraseDiff):
        return diff
    if isinstance(diff, dict):
        try:
            return ParaphraseDiff.from_json(diff)
        except Exception as exc:  # noqa: BLE001
            raise InvalidDiffPayloadError(f"diff dict 解析失败：{exc}") from exc
    raise InvalidDiffPayloadError(
        f"diff 入参必须为 ParaphraseDiff 或 dict，实际 {type(diff).__name__}"
    )


def _diff_to_pairs(diff: ParaphraseDiff) -> set[tuple[str, str]]:
    """将 diff 转为 ``{(before, after), ...}`` 集合。"""
    pairs: set[tuple[str, str]] = set()
    for before, after in zip(diff.before, diff.after, strict=False):
        # 仅保留非空对；空串代表「原文无/新增」，对 Jaccard 无区分度
        if before or after:
            pairs.add((before, after))
    return pairs


# ---------------------------------------------------------------------------
# 重建工具
# ---------------------------------------------------------------------------


def reconstruct_from_diff(
    diff: Union[ParaphraseDiff, dict],
) -> tuple[str, str]:
    """由 diff 重建 ``(before_text, after_text)`` 草稿。

    注意：仅按 ``diff.before / diff.after`` 顺序拼接得到草稿文本；
    ``positions`` 字段在当前实现中用于完整性校验，不参与字符串重建
    （避免误把空字符串当作有效偏移）。

    Args:
        diff: ``ParaphraseDiff`` 实例或 ``ParaphraseDiff.to_json()`` 输出。

    Returns:
        ``(before_text, after_text)`` 二元组；空 diff 返回 ``("", "")``。

    Raises:
        InvalidDiffPayloadError: diff 入参非法。
    """
    coerced = _coerce_diff(diff)
    if not coerced.before and not coerced.after:
        return ("", "")
    before_text = "".join(b for b in coerced.before)
    after_text = "".join(a for a in coerced.after)
    return before_text, after_text


def diff_is_empty(diff: Union[ParaphraseDiff, dict]) -> bool:
    """判定 diff 是否为空（before / after 均为空）。"""
    coerced = _coerce_diff(diff)
    return len(coerced.before) == 0 and len(coerced.after) == 0


# ---------------------------------------------------------------------------
# Jaccard 相似度
# ---------------------------------------------------------------------------


def compute_jaccard(
    diff_a: Union[ParaphraseDiff, dict, None],
    diff_b: Union[ParaphraseDiff, dict, None],
) -> float:
    """计算两个 diff 的 Jaccard 相似度。

    算法：
        1. 将每个 diff 转为 ``(before, after)`` 集合；
        2. ``jaccard = |A ∩ B| / |A ∪ B|``；
        3. 若 ``A ∪ B`` 为空集，返回 ``0.0``。

    说明：使用**词对**而非单词作为集合元素，可同时感知「替换位置」与
    「替换内容」差异，避免两个无关 diff 因共享高频词而虚高。

    Args:
        diff_a: 候选 diff A；``None`` 视为空 diff。
        diff_b: 候选 diff B；``None`` 视为空 diff。

    Returns:
        ``[0.0, 1.0]`` 区间的浮点相似度。
    """
    set_a = _diff_to_pairs(_coerce_diff(diff_a)) if diff_a is not None else set()
    set_b = _diff_to_pairs(_coerce_diff(diff_b)) if diff_b is not None else set()

    if not set_a and not set_b:
        return 0.0
    union = set_a | set_b
    if not union:
        return 0.0
    intersection = set_a & set_b
    return len(intersection) / len(union)


# ---------------------------------------------------------------------------
# 反查 prompt_hash
# ---------------------------------------------------------------------------


def recover_prompt_hash_from_diff(
    diff: Union[ParaphraseDiff, dict],
    registry: PromptRegistry,
    *,
    threshold: float = 0.85,
) -> Optional[str]:
    """从 diff 反查 prompt_hash。

    遍历 ``registry.iter_diff_candidates()``，对每条候选计算 Jaccard，
    命中阈值（默认 0.85）即返回该候选的 ``prompt_hash``。

    Args:
        diff: 查询 diff；空 diff 直接返回 ``None``。
        registry: ``PromptRegistry`` 实例，需已通过
            ``register_diff_candidate`` 登记候选。
        threshold: 命中阈值；超出 ``[0.0, 1.0]`` 区间时抛 :class:`ValueError`。

    Returns:
        命中的 prompt SM3 hex；未命中返回 ``None``。

    Raises:
        ValueError: threshold 非法。
        InvalidDiffPayloadError: diff 入参非法。
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold 必须在 [0.0, 1.0] 区间，实际 {threshold}")
    coerced = _coerce_diff(diff)
    if not coerced.before and not coerced.after:
        logger.debug("recover_prompt_hash_from_diff: 空 diff，跳过反查")
        return None

    best_hash: Optional[str] = None
    best_sim: float = -1.0
    for _agent_id, prompt_hash, candidate in registry.iter_diff_candidates():
        sim = compute_jaccard(coerced, candidate)
        if sim >= threshold and sim > best_sim:
            best_hash = prompt_hash
            best_sim = sim
    if best_hash is not None:
        logger.info(
            "paraphrase diff 反查命中：prompt_hash=%s sim=%.4f",
            best_hash[:16] + "...",
            best_sim,
        )
    else:
        logger.debug("paraphrase diff 反查未命中（threshold=%.2f）", threshold)
    return best_hash


def recover_with_detail(
    diff: Union[ParaphraseDiff, dict],
    registry: PromptRegistry,
    *,
    threshold: float = 0.85,
) -> RecoveryResult:
    """从 diff 反查并返回完整 ``RecoveryResult``（含相似度 / agent_id / 索引）。

    与 ``recover_prompt_hash_from_diff`` 同语义，但额外返回命中细节，
    便于审计与报告输出；未命中时 ``prompt_hash=None, agent_id="",
    similarity=0.0, matched_index=-1``。

    Args:
        diff: 查询 diff。
        registry: 已注册候选的 ``PromptRegistry`` 实例。
        threshold: 命中阈值；非法区间抛 :class:`ValueError`。

    Returns:
        :class:`RecoveryResult` 实例。

    Raises:
        ValueError: threshold 非法。
        InvalidDiffPayloadError: diff 入参非法。
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold 必须在 [0.0, 1.0] 区间，实际 {threshold}")
    coerced = _coerce_diff(diff)
    if not coerced.before and not coerced.after:
        return RecoveryResult(
            prompt_hash=None,
            agent_id="",
            similarity=0.0,
            matched_index=-1,
            notes="empty diff; skipped",
        )

    best_hash: Optional[str] = None
    best_agent: str = ""
    best_sim: float = -1.0
    best_idx: int = -1
    total = 0
    for agent_id, prompt_hash, candidate in registry.iter_diff_candidates():
        sim = compute_jaccard(coerced, candidate)
        total += 1
        if sim >= threshold and sim > best_sim:
            best_hash = prompt_hash
            best_agent = agent_id
            best_sim = sim
            best_idx = total - 1

    if best_hash is None:
        return RecoveryResult(
            prompt_hash=None,
            agent_id="",
            similarity=0.0,
            matched_index=-1,
            notes=f"miss; scanned {total} candidate(s)",
        )
    return RecoveryResult(
        prompt_hash=best_hash,
        agent_id=best_agent,
        similarity=best_sim,
        matched_index=best_idx,
        notes=f"hit; scanned {total} candidate(s)",
    )


# ---------------------------------------------------------------------------
# 辅助：批量反查
# ---------------------------------------------------------------------------


def batch_recover(
    diffs: Iterable[Union[ParaphraseDiff, dict]],
    registry: PromptRegistry,
    *,
    threshold: float = 0.85,
) -> list[RecoveryResult]:
    """对一批 diff 依次反查，返回 ``RecoveryResult`` 列表。

    Args:
        diffs: 待反查的 diff 列表（支持 ``ParaphraseDiff`` 或 dict）。
        registry: 已注册候选的 ``PromptRegistry`` 实例。
        threshold: 命中阈值。

    Returns:
        与 ``diffs`` 一一对应的 ``RecoveryResult`` 列表。
    """
    return [recover_with_detail(d, registry, threshold=threshold) for d in diffs]


__all__ = [
    "InvalidDiffPayloadError",
    "ParaphraseDiffError",
    "RecoveryResult",
    "batch_recover",
    "compute_jaccard",
    "diff_is_empty",
    "recover_prompt_hash_from_diff",
    "recover_with_detail",
    "reconstruct_from_diff",
]