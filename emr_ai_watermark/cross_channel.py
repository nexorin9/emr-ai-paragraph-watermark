"""M9 · 双通道一致性检查器（cross_channel.py）。

本模块在 ``extract_zwc_only``（task 23）与 ``extract_paraphrase_only``（task 24）
**两侧独立结果**的基础上做交叉验证，目的是发现「零宽通道与同义通道指向不同
agent」这种最危险的伪造情形。设计要点：

1. **职责单一**：仅做「双通道命中结果的一致性比对」+ 输出 ``CrossCheckResult``；
   不参与 Ed25519 验签（task 13 / task 31 已专门处理），不参与 verdict 升级
   （task 13 集成时会基于本模块的 ``consistent`` 字段进一步升级到 RED）。
2. **调用方式**：对 ``signed_text`` 同时调用两个单通道切片，捕获
   :class:`ZwcCapacityFallback`（payload 超长）作为「zwc 通道不可用」而非失败。
3. **一致性规则**：
    * 双通道均未命中 → ``consistent=True``（均无命中 = 一致地未命中），
      ``confidence=0.0``；
    * 仅一侧命中 → ``consistent=True``（单通道置信，非冲突），``confidence``
      取决于哪一侧命中（zwc 通道稍高，因其 payload 是结构化的 SM3 指纹）；
    * 双通道均命中且 ``matched_agent_id`` 与 ``matched_prompt_hash`` 都一致
      → ``consistent=True``，``confidence=1.0``；
    * 双通道均命中但 ``matched_agent_id`` 或 ``matched_prompt_hash`` 不一致
      → ``consistent=False``，``confidence=0.0``，**强烈暗示伪造或篡改**，
      调用方应升级 verdict=RED 并告警。
4. **不冒充通过硬约束**：当双通道均未命中时，本模块输出的
   ``recommended_agent_id`` / ``recommended_prompt_hash`` 字段强制为 ``None``；
   当双通道冲突时，**不**擅自挑一侧写入 ``recommended_*``，仅在
   ``notes`` 中标注冲突方向。
5. **签名无关**：本模块不调用 Ed25519 验签；task 13 / task 31 集成时会在
   ``verify.py`` / ``verdict.py`` 中读取本模块 ``consistent`` 字段并升级 verdict。

异常层级::

    CrossChannelError
    ├── CrossChannelConfigError   (registry 非 PromptRegistry / signed_text 非 str)
    └── (其它边界由 TypeError / ValueError 统一抛出)

反拟真纪律
==========

* 仅做字段一致性比对，不假设任何具体 prompt_hash / agent_id 内容；
* 测试用例使用 ``data/registry.yaml`` 的占位 hash，与其它模块解耦；
* 不混入真实 patient_id / 真实诊断日期组合。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from .extract import ExtractResult, Verdict
from .extract_paraphrase import extract_paraphrase_only
from .extract_zwc import (
    ZwcCapacityFallback,
    ZWCExtractError,
    extract_zwc_only,
)
from .registry import PromptRegistry

logger = logging.getLogger(__name__)


__all__ = [
    "CrossChannelError",
    "CrossChannelConfigError",
    "CrossCheckResult",
    "cross_check",
]


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class CrossChannelError(Exception):
    """cross_channel 模块异常基类。"""


class CrossChannelConfigError(CrossChannelError):
    """cross_check 配置错误（registry 类型错 / signed_text 非 str）。"""


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class CrossCheckResult:
    """双通道一致性检查结果。

    Attributes:
        matched_zwc: 零宽通道单切片 ``ExtractResult``；通道不可用时为 ``None``。
        matched_paraphrase: 同义通道单切片 ``ExtractResult``；通道不可用时为 ``None``。
        consistent: 双通道结果是否一致（详见模块 docstring）。
        confidence: ``[0.0, 1.0]`` 区间的一致性置信度（详见模块 docstring）。
        recommended_agent_id: 推荐 agent_id（双通道一致命中时 = 该 agent；
            单通道命中时 = 该通道结果；冲突时 = ``None``）。
        recommended_prompt_hash: 推荐 prompt_hash（同上规则）。
        recommended_verdict: 推荐 verdict 升级方向（与 task 13 集成）：
            consistent=True + both 命中 → GREEN；单通道命中 → YELLOW；
            双通道冲突 → RED；均未命中 → UNKNOWN。
        reasons: 人可读原因列表（包含冲突 / 单通道 / 双通道未命中等）。
    """

    matched_zwc: Optional[ExtractResult] = None
    matched_paraphrase: Optional[ExtractResult] = None
    consistent: bool = True
    confidence: float = 0.0
    recommended_agent_id: Optional[str] = None
    recommended_prompt_hash: Optional[str] = None
    recommended_verdict: Verdict = Verdict.UNKNOWN
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """返回 JSON-safe 字典（便于 audit / report 复用）。"""
        return {
            "matched_zwc": self.matched_zwc.to_dict() if self.matched_zwc else None,
            "matched_paraphrase": (
                self.matched_paraphrase.to_dict() if self.matched_paraphrase else None
            ),
            "consistent": self.consistent,
            "confidence": round(self.confidence, 4),
            "recommended_agent_id": self.recommended_agent_id,
            "recommended_prompt_hash": self.recommended_prompt_hash,
            "recommended_verdict": self.recommended_verdict.value,
            "reasons": list(self.reasons),
        }


# ---------------------------------------------------------------------------
# 辅助：构造推荐 verdict
# ---------------------------------------------------------------------------


def _recommended_verdict(
    zwc_hit: bool,
    paraphrase_hit: bool,
    consistent: bool,
) -> Verdict:
    """根据通道命中状态推导出推荐的 verdict 升级方向。

    规则（与 extract.py / task 31 verdict.py 对齐）：
        * 双通道均命中 + consistent=True → GREEN（高置信）
        * 仅 zwc 命中 + consistent=True → YELLOW（单通道）
        * 仅 paraphrase 命中 + consistent=True → YELLOW（单通道）
        * 双通道均未命中 + consistent=True → UNKNOWN（不冒充通过）
        * consistent=False → RED（强烈暗示伪造 / 篡改）
    """
    if not consistent:
        return Verdict.RED
    if zwc_hit and paraphrase_hit:
        return Verdict.GREEN
    if zwc_hit or paraphrase_hit:
        return Verdict.YELLOW
    return Verdict.UNKNOWN


# ---------------------------------------------------------------------------
# 辅助：从单通道结果判断是否「真正命中」
# ---------------------------------------------------------------------------


def _is_zwc_hit(result: Optional[ExtractResult]) -> bool:
    """零宽通道是否真正命中（zwc_extracted=True 且 matched_agent_id 非空）。"""
    if result is None:
        return False
    return bool(result.zwc_extracted) and bool(result.matched_agent_id)


def _is_paraphrase_hit(result: Optional[ExtractResult]) -> bool:
    """同义通道是否真正命中（paraphrase_extracted=True 且 matched_agent_id 非空）。"""
    if result is None:
        return False
    return bool(result.paraphrase_extracted) and bool(result.matched_agent_id)


# ---------------------------------------------------------------------------
# 主入口：cross_check
# ---------------------------------------------------------------------------


def cross_check(
    signed_text: str,
    registry: PromptRegistry,
    *,
    paragraph_id: str = "",
    paraphrase_threshold: float = 0.85,
    output_mode: str = "verbose",
) -> CrossCheckResult:
    """对 ``signed_text`` 同时跑双通道独立切片并比对结果。

    Args:
        signed_text: 待检查的文本（含零宽 + 可见水印段落）。
        registry: :class:`PromptRegistry` 实例；不可为 ``None``。
        paragraph_id: 段落 ID（透传到两个切片）。
        paraphrase_threshold: 透传到 ``extract_paraphrase_only`` 的相似度阈值。
        output_mode: 透传到两个切片的 ``"verbose"`` / ``"minimal"``。

    Returns:
        :class:`CrossCheckResult`。

    Raises:
        CrossChannelConfigError: ``registry`` 不是 ``PromptRegistry`` /
            ``signed_text`` 非 str / ``output_mode`` 非法 /
            ``paraphrase_threshold`` 越界。
        TypeError: ``registry`` 不是 ``PromptRegistry``。
        ValueError: ``output_mode`` 非法 / ``paraphrase_threshold`` 越界。

    Notes:
        * 任一通道抛 :class:`ZwcCapacityFallback`（payload 超长）→ 视为
          「通道不可用」而非失败，``matched_zwc`` / ``matched_paraphrase``
          字段仍保留对方的单通道结果；
        * 任一通道抛其它异常 → 静默记 ``reasons``，对应字段为 ``None``；
        * ``consistent`` 与 ``confidence`` 的语义详见模块 docstring。
    """
    # ------------------------------------------------------------------
    # 1) 参数校验
    # ------------------------------------------------------------------
    if not isinstance(registry, PromptRegistry):
        raise CrossChannelConfigError(
            f"registry 必须为 PromptRegistry 实例，实际 {type(registry).__name__}"
        )
    if not isinstance(signed_text, str):
        raise CrossChannelConfigError(
            f"signed_text 必须为 str，实际 {type(signed_text).__name__}"
        )
    if output_mode not in ("verbose", "minimal"):
        raise CrossChannelConfigError(
            f"output_mode 必须为 'verbose' 或 'minimal'，实际 {output_mode!r}"
        )
    if not 0.0 <= paraphrase_threshold <= 1.0:
        raise CrossChannelConfigError(
            f"paraphrase_threshold 必须在 [0.0, 1.0] 区间，实际 {paraphrase_threshold}"
        )

    reasons: List[str] = []
    zwc_result: Optional[ExtractResult] = None
    paraphrase_result: Optional[ExtractResult] = None

    # ------------------------------------------------------------------
    # 2) 零宽通道
    #
    # ``ZwcCapacityFallback``（payload 超长）不视为致命错误；视为「通道
    # 不可用」，让同义通道独自完成交叉验证。
    # ------------------------------------------------------------------
    try:
        zwc_result = extract_zwc_only(
            signed_text,
            registry=registry,
            output_mode=output_mode,
            paragraph_id=paragraph_id,
        )
    except ZwcCapacityFallback as exc:
        reasons.append(f"zwc channel unavailable (capacity fallback): {exc}")
        logger.debug("cross_check: zwc 通道不可用（payload 超长）")
        zwc_result = None
    except ZWCExtractError as exc:
        reasons.append(f"zwc channel failed: {exc}")
        logger.debug("cross_check: zwc 通道失败：%s", exc)
        zwc_result = None
    except Exception as exc:  # noqa: BLE001
        reasons.append(f"zwc channel unexpected error: {exc}")
        logger.warning("cross_check: zwc 通道异常：%s", exc)
        zwc_result = None

    # ------------------------------------------------------------------
    # 3) 同义通道
    # ------------------------------------------------------------------
    try:
        paraphrase_result = extract_paraphrase_only(
            signed_text,
            registry=registry,
            similarity_threshold=paraphrase_threshold,
            output_mode=output_mode,
            paragraph_id=paragraph_id,
        )
    except Exception as exc:  # noqa: BLE001
        reasons.append(f"paraphrase channel unexpected error: {exc}")
        logger.warning("cross_check: paraphrase 通道异常：%s", exc)
        paraphrase_result = None

    # ------------------------------------------------------------------
    # 4) 比对
    # ------------------------------------------------------------------
    zwc_hit = _is_zwc_hit(zwc_result)
    paraphrase_hit = _is_paraphrase_hit(paraphrase_result)

    if not zwc_hit and not paraphrase_hit:
        # 双通道均未命中：一致地未命中，confidence=0.0
        reasons.append("both channels missed; consistent by absence")
        return CrossCheckResult(
            matched_zwc=zwc_result,
            matched_paraphrase=paraphrase_result,
            consistent=True,
            confidence=0.0,
            recommended_agent_id=None,
            recommended_prompt_hash=None,
            recommended_verdict=Verdict.UNKNOWN,
            reasons=reasons,
        )

    if zwc_hit and not paraphrase_hit:
        # 仅 zwc 命中：单通道置信，confidence=0.7（zwc 更结构化）
        assert zwc_result is not None  # for type checker
        reasons.append("zwc only hit; single-channel confidence")
        return CrossCheckResult(
            matched_zwc=zwc_result,
            matched_paraphrase=paraphrase_result,
            consistent=True,
            confidence=0.7,
            recommended_agent_id=zwc_result.matched_agent_id,
            recommended_prompt_hash=zwc_result.matched_prompt_hash,
            recommended_verdict=Verdict.YELLOW,
            reasons=reasons,
        )

    if paraphrase_hit and not zwc_hit:
        # 仅 paraphrase 命中：单通道置信，confidence=0.6
        assert paraphrase_result is not None  # for type checker
        reasons.append("paraphrase only hit; single-channel confidence")
        return CrossCheckResult(
            matched_zwc=zwc_result,
            matched_paraphrase=paraphrase_result,
            consistent=True,
            confidence=0.6,
            recommended_agent_id=paraphrase_result.matched_agent_id,
            recommended_prompt_hash=paraphrase_result.matched_prompt_hash,
            recommended_verdict=Verdict.YELLOW,
            reasons=reasons,
        )

    # ------------------------------------------------------------------
    # 5) 双通道均命中 → 比对 agent_id / prompt_hash
    # ------------------------------------------------------------------
    assert zwc_result is not None and paraphrase_result is not None
    zwc_agent = zwc_result.matched_agent_id or ""
    zwc_hash = zwc_result.matched_prompt_hash or ""
    para_agent = paraphrase_result.matched_agent_id or ""
    para_hash = paraphrase_result.matched_prompt_hash or ""

    if zwc_agent == para_agent and zwc_hash == para_hash:
        reasons.append("both channels hit with identical agent_id and prompt_hash")
        return CrossCheckResult(
            matched_zwc=zwc_result,
            matched_paraphrase=paraphrase_result,
            consistent=True,
            confidence=1.0,
            recommended_agent_id=zwc_agent,
            recommended_prompt_hash=zwc_hash,
            recommended_verdict=Verdict.GREEN,
            reasons=reasons,
        )

    # 双通道冲突：consistent=False + RED
    reasons.append(
        f"channel conflict: zwc=({zwc_agent},{zwc_hash[:8]}…) "
        f"paraphrase=({para_agent},{para_hash[:8]}…)"
    )
    return CrossCheckResult(
        matched_zwc=zwc_result,
        matched_paraphrase=paraphrase_result,
        consistent=False,
        confidence=0.0,
        recommended_agent_id=None,
        recommended_prompt_hash=None,
        recommended_verdict=Verdict.RED,
        reasons=reasons,
    )