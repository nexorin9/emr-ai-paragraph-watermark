"""M1 · 同义改写 diff 反查单元测试。

覆盖任务 18 的全部验收点：
    * ``reconstruct_from_diff`` 双向重建（30 段 round-trip）；
    * ``compute_jaccard`` 边界值（0.84 / 0.85 / 0.86）+ 全相同/全不同；
    * ``recover_prompt_hash_from_diff`` 已知 diff 命中（sim >= 0.85）；
    * 未知 diff 返回 ``None``；
    * dict 入参与 ParaphraseDiff 入参等价；
    * 阈值非法 / 空 diff / 空 candidate 边界。

反拟真纪律
==========

测试中所有 prompt_hash 使用 64 字符小写 hex 占位（与 ``data/registry.yaml``
保持一致），不混入真实批号 / 效期 / 患者化名等生产数据。
"""

from __future__ import annotations

import pytest

from emr_ai_watermark.paraphrase import ParaphraseDiff
from emr_ai_watermark.paraphrase_diff import (
    InvalidDiffPayloadError,
    ParaphraseDiffError,
    RecoveryResult,
    batch_recover,
    compute_jaccard,
    diff_is_empty,
    recover_prompt_hash_from_diff,
    recover_with_detail,
    reconstruct_from_diff,
)
from emr_ai_watermark.registry import (
    NotRegistered,
    PromptRegistry,
    RegistryEntry,
)


# ---------------------------------------------------------------------------
# 测试 fixtures
# ---------------------------------------------------------------------------


def _make_entry(agent_id: str, prompt_hash: str) -> RegistryEntry:
    """构造最小可用的 ``RegistryEntry``（prompt_hash 必须是 64 字符 hex）。"""
    return RegistryEntry(
        agent_id=agent_id,
        role="合理用药审查",
        department="药学部",
        prompt_version="1.0.0",
        prompt_hash=prompt_hash,
        training_cutoff_month="2026-04",
        model_family="internal-qc-llm",
        notes="<EXAMPLE_NOTE>",
    )


_PROMPT_A = "9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e"
_PROMPT_B = "1a2b3c4d5e6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e8f"
_PROMPT_C = "5e6f7081928374a5b6c7d8e9f0a1b2c3d4e5f6071829a4b5c6d7e8f9a0b1c2d3"


def _build_registry_with_candidates() -> PromptRegistry:
    """构造预置 5 条候选 diff 的 ``PromptRegistry``。"""
    entries = {
        "agent-rug-check-v1.7": _make_entry("agent-rug-check-v1.7", _PROMPT_A),
        "agent-antibiotic-v0.9": _make_entry("agent-antibiotic-v0.9", _PROMPT_B),
    }
    reg = PromptRegistry(_entries=entries)
    # 注册 5 条候选 diff，覆盖 agent-A 3 条 / agent-B 2 条
    reg.register_diff_candidate(
        "agent-rug-check-v1.7",
        ParaphraseDiff(
            before=("患者", "目前"),
            after=("病员", "现阶段"),
            positions=((0, 2), (3, 5)),
            engine="rule",
            model_id="rule-fallback",
        ),
    )
    reg.register_diff_candidate(
        "agent-rug-check-v1.7",
        ParaphraseDiff(
            before=("建议", "复查"),
            after=("推荐", "再次检查"),
            positions=((10, 12), (20, 22)),
            engine="rule",
            model_id="rule-fallback",
        ),
    )
    reg.register_diff_candidate(
        "agent-rug-check-v1.7",
        ParaphraseDiff(
            before=("情况",),
            after=("状况",),
            positions=((5, 7),),
            engine="rule",
            model_id="rule-fallback",
        ),
    )
    reg.register_diff_candidate(
        "agent-antibiotic-v0.9",
        ParaphraseDiff(
            before=("提示", "继续"),
            after=("显示", "持续"),
            positions=((0, 2), (4, 6)),
            engine="rule",
            model_id="rule-fallback",
        ),
    )
    reg.register_diff_candidate(
        "agent-antibiotic-v0.9",
        ParaphraseDiff(
            before=("密切", "观察"),
            after=("严密", "监测"),
            positions=((8, 10), (12, 14)),
            engine="rule",
            model_id="rule-fallback",
        ),
    )
    return reg


# ---------------------------------------------------------------------------
# reconstruct_from_diff
# ---------------------------------------------------------------------------


class TestReconstructFromDiff:
    """``reconstruct_from_diff`` 双向重建。"""

    def test_round_trip_simple(self) -> None:
        diff = ParaphraseDiff(
            before=("患者", "目前"),
            after=("病员", "现阶段"),
            positions=((0, 2), (3, 5)),
            engine="rule",
            model_id="m",
        )
        before_text, after_text = reconstruct_from_diff(diff)
        assert before_text == "患者目前"
        assert after_text == "病员现阶段"

    def test_round_trip_from_json(self) -> None:
        diff = ParaphraseDiff(
            before=("建议", "复查"),
            after=("推荐", "再次检查"),
            positions=((10, 12), (20, 22)),
            engine="rule",
            model_id="m",
        )
        # 从 JSON dict 重建
        json_dict = diff.to_json()
        before_text, after_text = reconstruct_from_diff(json_dict)
        assert before_text == "建议复查"
        assert after_text == "推荐再次检查"

    def test_empty_diff_returns_empty_strings(self) -> None:
        diff = ParaphraseDiff(before=(), after=(), positions=(), engine="none")
        assert reconstruct_from_diff(diff) == ("", "")

    def test_invalid_payload_raises(self) -> None:
        with pytest.raises(InvalidDiffPayloadError):
            reconstruct_from_diff(12345)  # type: ignore[arg-type]

    def test_invalid_dict_payload_raises(self) -> None:
        with pytest.raises(InvalidDiffPayloadError):
            # 非 dict 类型时也会被识别
            reconstruct_from_diff([])  # type: ignore[arg-type]

    @pytest.mark.parametrize("idx", list(range(30)))
    def test_30_diff_round_trip(self, idx: int) -> None:
        """30 段合成 diff round-trip。"""
        # 构造 30 个略有差异的 diff；每段 2-3 个词对
        seed = idx % 5
        pairs_pool = [
            [("患者", "病员"), ("目前", "现阶段")],
            [("建议", "推荐"), ("复查", "再次检查"), ("随访", "跟踪")],
            [("提示", "表明"), ("考虑", "疑似")],
            [("观察", "监测"), ("记录", "登记")],
            [("处理", "处置"), ("稳定", "平稳")],
        ]
        pairs = pairs_pool[seed]
        diff = ParaphraseDiff(
            before=tuple(p[0] for p in pairs),
            after=tuple(p[1] for p in pairs),
            positions=tuple((i * 5, i * 5 + len(p[0])) for i, p in enumerate(pairs)),
            engine="rule",
            model_id=f"m-{idx}",
        )
        before_text, after_text = reconstruct_from_diff(diff)
        assert before_text == "".join(p[0] for p in pairs)
        assert after_text == "".join(p[1] for p in pairs)
        # JSON round-trip 也应一致
        before_json, after_json = reconstruct_from_diff(diff.to_json())
        assert before_json == before_text
        assert after_json == after_text


# ---------------------------------------------------------------------------
# compute_jaccard
# ---------------------------------------------------------------------------


class TestComputeJaccard:
    """``compute_jaccard`` 边界值。"""

    def test_identical_diff_returns_one(self) -> None:
        diff = ParaphraseDiff(
            before=("患者", "目前"),
            after=("病员", "现阶段"),
            positions=((0, 2), (3, 5)),
            engine="rule",
            model_id="",
        )
        assert compute_jaccard(diff, diff) == pytest.approx(1.0)

    def test_disjoint_diff_returns_zero(self) -> None:
        diff_a = ParaphraseDiff(
            before=("患者",),
            after=("病员",),
            positions=((0, 2),),
            engine="rule",
            model_id="",
        )
        diff_b = ParaphraseDiff(
            before=("复查",),
            after=("复检",),
            positions=((0, 2),),
            engine="rule",
            model_id="",
        )
        assert compute_jaccard(diff_a, diff_b) == 0.0

    def test_both_empty_returns_zero(self) -> None:
        empty_a = ParaphraseDiff(before=(), after=(), positions=(), engine="none")
        empty_b = ParaphraseDiff(before=(), after=(), positions=(), engine="none")
        assert compute_jaccard(empty_a, empty_b) == 0.0

    def test_one_empty_returns_zero(self) -> None:
        empty = ParaphraseDiff(before=(), after=(), positions=(), engine="none")
        non_empty = ParaphraseDiff(
            before=("患者",), after=("病员",), positions=((0, 2),), engine="rule", model_id=""
        )
        assert compute_jaccard(empty, non_empty) == 0.0
        assert compute_jaccard(non_empty, empty) == 0.0

    def test_dict_input_equivalent_to_diff_input(self) -> None:
        diff = ParaphraseDiff(
            before=("患者", "目前"),
            after=("病员", "现阶段"),
            positions=((0, 2), (3, 5)),
            engine="rule",
            model_id="",
        )
        assert compute_jaccard(diff, diff.to_json()) == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "pairs_a, pairs_b, expected_jaccard",
        [
            # 0.85 边界：A 含 17 共享 + 3 独占；B 仅含 17 共享。
            # |A ∩ B| = 17，|A ∪ B| = 17 + 3 = 20 → 17/20 = 0.85
            (
                [("w" + str(i), "x" + str(i)) for i in range(17)]
                + [("u" + str(i), "v" + str(i)) for i in range(3)],
                [("w" + str(i), "x" + str(i)) for i in range(17)],
                17 / 20,
            ),
            # 0.84 边界：A 含 16 共享 + 3 独占；B 仅含 16 共享。
            # 16/19 ≈ 0.8421（在 0.84–0.85 之间）
            (
                [("w" + str(i), "x" + str(i)) for i in range(16)]
                + [("u" + str(i), "v" + str(i)) for i in range(3)],
                [("w" + str(i), "x" + str(i)) for i in range(16)],
                16 / 19,
            ),
            # 0.86 边界：A 含 18 共享 + 3 独占；B 仅含 18 共享。
            # 18/21 ≈ 0.8571（在 0.85–0.86 之间，刚跨过命中阈值）
            (
                [("w" + str(i), "x" + str(i)) for i in range(18)]
                + [("u" + str(i), "v" + str(i)) for i in range(3)],
                [("w" + str(i), "x" + str(i)) for i in range(18)],
                18 / 21,
            ),
        ],
    )
    def test_jaccard_boundary_values(
        self,
        pairs_a: list[tuple[str, str]],
        pairs_b: list[tuple[str, str]],
        expected_jaccard: float,
    ) -> None:
        """精确断言 Jaccard 在 0.84 / 0.85 / 0.86 边界附近。"""
        diff_a = ParaphraseDiff(
            before=tuple(p[0] for p in pairs_a),
            after=tuple(p[1] for p in pairs_a),
            positions=tuple((i * 5, i * 5 + 2) for i in range(len(pairs_a))),
            engine="rule",
            model_id="",
        )
        diff_b = ParaphraseDiff(
            before=tuple(p[0] for p in pairs_b),
            after=tuple(p[1] for p in pairs_b),
            positions=tuple((i * 5, i * 5 + 2) for i in range(len(pairs_b))),
            engine="rule",
            model_id="",
        )
        assert compute_jaccard(diff_a, diff_b) == pytest.approx(expected_jaccard, abs=1e-9)

    def test_partial_overlap(self) -> None:
        # 5 元素集合中共享 3 个 → 3/7 ≈ 0.4286
        a = ParaphraseDiff(
            before=("a", "b", "c", "d", "e"),
            after=("A", "B", "C", "D", "E"),
            positions=((0, 1), (2, 3), (4, 5), (6, 7), (8, 9)),
            engine="rule",
            model_id="",
        )
        b = ParaphraseDiff(
            before=("a", "b", "c", "x", "y"),
            after=("A", "B", "C", "X", "Y"),
            positions=((0, 1), (2, 3), (4, 5), (6, 7), (8, 9)),
            engine="rule",
            model_id="",
        )
        assert compute_jaccard(a, b) == pytest.approx(3 / 7)


# ---------------------------------------------------------------------------
# recover_prompt_hash_from_diff
# ---------------------------------------------------------------------------


class TestRecoverPromptHashFromDiff:
    """``recover_prompt_hash_from_diff`` 主反查路径。"""

    def test_known_diff_hit_default_threshold(self) -> None:
        reg = _build_registry_with_candidates()
        # 完全相同的 diff 应命中
        query = ParaphraseDiff(
            before=("患者", "目前"),
            after=("病员", "现阶段"),
            positions=((0, 2), (3, 5)),
            engine="rule",
            model_id="",
        )
        assert recover_prompt_hash_from_diff(query, reg) == _PROMPT_A

    def test_known_diff_hit_b_agent(self) -> None:
        reg = _build_registry_with_candidates()
        query = ParaphraseDiff(
            before=("提示", "继续"),
            after=("显示", "持续"),
            positions=((0, 2), (4, 6)),
            engine="rule",
            model_id="",
        )
        assert recover_prompt_hash_from_diff(query, reg) == _PROMPT_B

    def test_unknown_diff_returns_none(self) -> None:
        reg = _build_registry_with_candidates()
        # 该 diff 与所有候选无重叠 → 返回 None
        query = ParaphraseDiff(
            before=("全新词", "另一词", "再一个"),
            after=("新版", "新版B", "新版C"),
            positions=((0, 3), (4, 7), (8, 11)),
            engine="rule",
            model_id="",
        )
        assert recover_prompt_hash_from_diff(query, reg) is None

    def test_empty_diff_returns_none(self) -> None:
        reg = _build_registry_with_candidates()
        empty = ParaphraseDiff(before=(), after=(), positions=(), engine="none")
        assert recover_prompt_hash_from_diff(empty, reg) is None

    def test_dict_input_equivalent(self) -> None:
        reg = _build_registry_with_candidates()
        diff = ParaphraseDiff(
            before=("患者", "目前"),
            after=("病员", "现阶段"),
            positions=((0, 2), (3, 5)),
            engine="rule",
            model_id="",
        )
        assert recover_prompt_hash_from_diff(diff.to_json(), reg) == _PROMPT_A

    def test_threshold_validation(self) -> None:
        reg = _build_registry_with_candidates()
        diff = ParaphraseDiff(
            before=("患者", "目前"),
            after=("病员", "现阶段"),
            positions=((0, 2), (3, 5)),
            engine="rule",
            model_id="",
        )
        with pytest.raises(ValueError):
            recover_prompt_hash_from_diff(diff, reg, threshold=1.5)
        with pytest.raises(ValueError):
            recover_prompt_hash_from_diff(diff, reg, threshold=-0.1)

    def test_no_candidates_returns_none(self) -> None:
        # 无候选库
        entries = {
            "agent-rug-check-v1.7": _make_entry("agent-rug-check-v1.7", _PROMPT_A),
        }
        reg = PromptRegistry(_entries=entries)
        query = ParaphraseDiff(
            before=("患者", "目前"),
            after=("病员", "现阶段"),
            positions=((0, 2), (3, 5)),
            engine="rule",
            model_id="",
        )
        assert recover_prompt_hash_from_diff(query, reg) is None

    def test_below_threshold_returns_none(self) -> None:
        """低于阈值不命中。"""
        reg = _build_registry_with_candidates()
        # 构造一个与第一条候选共享 1/5 元素的 diff（jaccard ≈ 0.20）
        query = ParaphraseDiff(
            before=("患者", "完全独立词1", "独立词2", "独立词3", "独立词4"),
            after=("病员", "X1", "X2", "X3", "X4"),
            positions=((0, 2), (3, 7), (8, 11), (12, 15), (16, 19)),
            engine="rule",
            model_id="",
        )
        # jaccard = 1 / 9 ≈ 0.111 → 必不命中默认 0.85
        assert recover_prompt_hash_from_diff(query, reg) is None

    def test_threshold_boundary_084_misses_085_hits(self) -> None:
        """0.84 边界不命中；0.85 边界命中；0.86 边界命中。

        为精确构造每个 Jaccard 值，候选大小需要随 query 调整（否则
        共享元素不会全部命中，Jaccard 会偏低于预期）。
        """
        # 0.84 边界：candidate=16 元素；query=16 shared + 3 unique
        # intersection=16, union=19 → 16/19 ≈ 0.8421 < 0.85 → miss
        reg_below = PromptRegistry(
            _entries={"agent-test-v1": _make_entry("agent-test-v1", _PROMPT_A)}
        )
        reg_below.register_diff_candidate(
            "agent-test-v1",
            ParaphraseDiff(
                before=tuple("w" + str(i) for i in range(16)),
                after=tuple("x" + str(i) for i in range(16)),
                positions=tuple((i * 5, i * 5 + 2) for i in range(16)),
                engine="rule",
                model_id="",
            ),
        )
        below = ParaphraseDiff(
            before=tuple("w" + str(i) for i in range(16))
            + tuple("u" + str(i) for i in range(3)),
            after=tuple("x" + str(i) for i in range(16))
            + tuple("v" + str(i) for i in range(3)),
            positions=tuple((i * 5, i * 5 + 2) for i in range(19)),
            engine="rule",
            model_id="",
        )
        assert recover_prompt_hash_from_diff(below, reg_below) is None

        # 0.85 边界：candidate=17 元素；query=17 shared + 3 unique
        # intersection=17, union=20 → 17/20 = 0.85 → hit（>= 阈值）
        reg_on = PromptRegistry(
            _entries={"agent-test-v1": _make_entry("agent-test-v1", _PROMPT_B)}
        )
        reg_on.register_diff_candidate(
            "agent-test-v1",
            ParaphraseDiff(
                before=tuple("w" + str(i) for i in range(17)),
                after=tuple("x" + str(i) for i in range(17)),
                positions=tuple((i * 5, i * 5 + 2) for i in range(17)),
                engine="rule",
                model_id="",
            ),
        )
        on = ParaphraseDiff(
            before=tuple("w" + str(i) for i in range(17))
            + tuple("u" + str(i) for i in range(3)),
            after=tuple("x" + str(i) for i in range(17))
            + tuple("v" + str(i) for i in range(3)),
            positions=tuple((i * 5, i * 5 + 2) for i in range(20)),
            engine="rule",
            model_id="",
        )
        assert recover_prompt_hash_from_diff(on, reg_on) == _PROMPT_B

        # 0.86 边界：candidate=18 元素；query=18 shared + 3 unique
        # intersection=18, union=21 → 18/21 ≈ 0.8571 > 0.85 → hit
        reg_above = PromptRegistry(
            _entries={"agent-test-v1": _make_entry("agent-test-v1", _PROMPT_C)}
        )
        reg_above.register_diff_candidate(
            "agent-test-v1",
            ParaphraseDiff(
                before=tuple("w" + str(i) for i in range(18)),
                after=tuple("x" + str(i) for i in range(18)),
                positions=tuple((i * 5, i * 5 + 2) for i in range(18)),
                engine="rule",
                model_id="",
            ),
        )
        above = ParaphraseDiff(
            before=tuple("w" + str(i) for i in range(18))
            + tuple("u" + str(i) for i in range(3)),
            after=tuple("x" + str(i) for i in range(18))
            + tuple("v" + str(i) for i in range(3)),
            positions=tuple((i * 5, i * 5 + 2) for i in range(21)),
            engine="rule",
            model_id="",
        )
        assert recover_prompt_hash_from_diff(above, reg_above) == _PROMPT_C

    def test_register_diff_for_unknown_agent_raises(self) -> None:
        reg = PromptRegistry(_entries={})
        diff = ParaphraseDiff(before=("a",), after=("A",), positions=((0, 1),), engine="rule", model_id="")
        with pytest.raises(NotRegistered):
            reg.register_diff_candidate("agent-unknown", diff)

    def test_clear_diff_candidates(self) -> None:
        reg = _build_registry_with_candidates()
        assert reg.diff_candidate_count() == 5
        removed = reg.clear_diff_candidates("agent-rug-check-v1.7")
        assert removed == 3
        assert reg.diff_candidate_count() == 2
        # 清空全部
        total = reg.clear_diff_candidates()
        assert total == 2
        assert reg.diff_candidate_count() == 0

    def test_invalid_diff_payload_raises(self) -> None:
        reg = _build_registry_with_candidates()
        with pytest.raises(InvalidDiffPayloadError):
            recover_prompt_hash_from_diff(None, reg)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# recover_with_detail / batch_recover
# ---------------------------------------------------------------------------


class TestRecoverWithDetail:
    """``recover_with_detail`` 返回完整命中信息。"""

    def test_hit_returns_full_detail(self) -> None:
        reg = _build_registry_with_candidates()
        query = ParaphraseDiff(
            before=("患者", "目前"),
            after=("病员", "现阶段"),
            positions=((0, 2), (3, 5)),
            engine="rule",
            model_id="",
        )
        result = recover_with_detail(query, reg)
        assert isinstance(result, RecoveryResult)
        assert result.is_hit is True
        assert result.prompt_hash == _PROMPT_A
        assert result.agent_id == "agent-rug-check-v1.7"
        assert result.similarity == pytest.approx(1.0)
        # ``iter_diff_candidates`` 按 agent_id 字典序遍历：agent-antibiotic
        # 在前 2 个位置，其后才是 agent-rug-check 的 3 条候选；该 query
        # 命中 agent-rug-check 的第 1 条候选，全局索引为 2。
        assert result.matched_index == 2
        assert "hit" in result.notes

    def test_miss_returns_zero_detail(self) -> None:
        reg = _build_registry_with_candidates()
        query = ParaphraseDiff(
            before=("全新词", "另一词", "再一个"),
            after=("新版", "新版B", "新版C"),
            positions=((0, 3), (4, 7), (8, 11)),
            engine="rule",
            model_id="",
        )
        result = recover_with_detail(query, reg)
        assert result.is_hit is False
        assert result.prompt_hash is None
        assert result.agent_id == ""
        assert result.similarity == 0.0
        assert result.matched_index == -1
        assert "miss" in result.notes

    def test_empty_diff_returns_empty_result(self) -> None:
        reg = _build_registry_with_candidates()
        empty = ParaphraseDiff(before=(), after=(), positions=(), engine="none")
        result = recover_with_detail(empty, reg)
        assert result.is_hit is False
        assert result.prompt_hash is None
        assert result.notes == "empty diff; skipped"

    def test_threshold_validation(self) -> None:
        reg = _build_registry_with_candidates()
        diff = ParaphraseDiff(
            before=("患者",), after=("病员",), positions=((0, 2),), engine="rule", model_id=""
        )
        with pytest.raises(ValueError):
            recover_with_detail(diff, reg, threshold=2.0)


class TestBatchRecover:
    """``batch_recover`` 批量反查。"""

    def test_batch_mixed_hit_miss(self) -> None:
        reg = _build_registry_with_candidates()
        diffs = [
            ParaphraseDiff(
                before=("患者", "目前"),
                after=("病员", "现阶段"),
                positions=((0, 2), (3, 5)),
                engine="rule",
                model_id="",
            ),
            ParaphraseDiff(
                before=("全新词",),
                after=("新版",),
                positions=((0, 3),),
                engine="rule",
                model_id="",
            ),
            ParaphraseDiff(
                before=("提示", "继续"),
                after=("显示", "持续"),
                positions=((0, 2), (4, 6)),
                engine="rule",
                model_id="",
            ),
        ]
        results = batch_recover(diffs, reg)
        assert len(results) == 3
        assert results[0].prompt_hash == _PROMPT_A
        assert results[1].prompt_hash is None
        assert results[2].prompt_hash == _PROMPT_B

    def test_batch_empty_input_returns_empty(self) -> None:
        reg = _build_registry_with_candidates()
        assert batch_recover([], reg) == []


# ---------------------------------------------------------------------------
# diff_is_empty
# ---------------------------------------------------------------------------


class TestDiffIsEmpty:
    """``diff_is_empty`` 辅助判定。"""

    def test_empty_diff_is_empty(self) -> None:
        diff = ParaphraseDiff(before=(), after=(), positions=(), engine="none")
        assert diff_is_empty(diff) is True

    def test_non_empty_diff_is_not_empty(self) -> None:
        diff = ParaphraseDiff(
            before=("患者",),
            after=("病员",),
            positions=((0, 2),),
            engine="rule",
            model_id="",
        )
        assert diff_is_empty(diff) is False


# ---------------------------------------------------------------------------
# 错误类型导出检查
# ---------------------------------------------------------------------------


def test_exception_inheritance() -> None:
    """确保自定义异常继承层级正确。"""
    assert issubclass(InvalidDiffPayloadError, ParaphraseDiffError)
    assert issubclass(ParaphraseDiffError, Exception)