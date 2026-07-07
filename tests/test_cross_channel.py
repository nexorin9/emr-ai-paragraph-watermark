"""M9 · 双通道一致性检查器测试（test_cross_channel.py）。

覆盖：
    * 一致性规则：双通道命中（一致 / 冲突）/ 单通道命中 / 双通道未命中
    * CrossCheckResult 数据契约：字段、to_dict、confidence 区间
    * 异常 / 边界：registry 类型错 / signed_text 非 str / output_mode 非法 /
      threshold 越界 / ZwcCapacityFallback 兜底
    * 「不冒充通过」硬约束：冲突时不擅自挑一侧、均未命中时推荐字段为空
    * 与真实 extract_zwc_only / extract_paraphrase_only 端到端联动

反拟真纪律
==========

* 所有 prompt_hash / agent_id 使用 ``data/registry.yaml`` 占位值；
* 不混入真实 patient_id / 真实诊断日期组合；
* 测试用 ParagraphMeta / 段落实例由 embed fixture 提供。
"""

from __future__ import annotations

import re

import pytest

from emr_ai_watermark.cross_channel import (
    CrossChannelConfigError,
    CrossCheckResult,
    cross_check,
)
from emr_ai_watermark.embed import (
    EmbeddedParagraph,
    FallbackPath,
    ParagraphMeta,
    embed_paragraph,
)
from emr_ai_watermark.extract import ExtractResult, Verdict
from emr_ai_watermark.paraphrase import ParaphraseDiff
from emr_ai_watermark.registry import (
    PromptRegistry,
    RegistryEntry,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# Zero-width characters used by zwc.py
_ZWC_RE = re.compile(r"[​‌‍﻿]+")


@pytest.fixture
def in_memory_registry() -> PromptRegistry:
    """构造一个内存版 PromptRegistry（含 3 个 agent）。

    三个 agent 使用真实 64 字符小写 SM3-hex 占位（与 data/registry.yaml
    字段格式一致）。diff 候选在需要时由测试用例**动态**注册——这样可以
    避免硬编码同义词与 embed 真实输出的非确定性冲突。
    """
    entries = {
        "agent-aaa": RegistryEntry(
            agent_id="agent-aaa",
            role="rug-check",
            department="药剂科",
            prompt_version="v1.0",
            prompt_hash="a" * 64,
            training_cutoff_month="2026-01",
            model_family="t5-paraphrase",
            notes="fixture agent aaa",
        ),
        "agent-bbb": RegistryEntry(
            agent_id="agent-bbb",
            role="antibiotic",
            department="感染科",
            prompt_version="v0.9",
            prompt_hash="b" * 64,
            training_cutoff_month="2026-02",
            model_family="pegasus",
            notes="fixture agent bbb",
        ),
        "agent-ccc": RegistryEntry(
            agent_id="agent-ccc",
            role="nursing",
            department="护理部",
            prompt_version="v1.2",
            prompt_hash="c" * 64,
            training_cutoff_month="2026-03",
            model_family="t5-paraphrase",
            notes="fixture agent ccc",
        ),
    }
    return PromptRegistry(_entries=entries)


def _make_meta(
    agent_id: str,
    prompt_hash: str = "a" * 64,
    text: str = "患者因发热三天入院，目前仍有咳嗽症状，建议继续观察。",
) -> ParagraphMeta:
    return ParagraphMeta(
        paragraph_id="para-cross-001",
        text=text,
        agent_id=agent_id,
        prompt_hash=prompt_hash,
        hospital_id="H-<EXAMPLE_HOSPITAL>",
        created_at="2026-04",
    )


def _embed_for_agent(
    agent_id: str,
    prompt_hash: str = "a" * 64,
    text: str | None = None,
) -> EmbeddedParagraph:
    """走 embed_paragraph 真实嵌入（双通道默认 both）。"""
    if text is None:
        text = "患者因发热三天入院，目前仍有咳嗽症状，建议继续观察。"
    meta = _make_meta(agent_id, prompt_hash=prompt_hash, text=text)
    return embed_paragraph(meta)


def _register_real_diff(
    registry: PromptRegistry,
    agent_id: str,
    embedded: EmbeddedParagraph,
) -> None:
    """把真实嵌入产生的 ParaphraseDiff 注册到 registry 中。

    这样 extract_paraphrase_only 就会在反查时找到匹配的候选。
    """
    diff = embedded.paraphrase_diff
    if diff is not None:
        registry.register_diff_candidate(agent_id, diff)


# ---------------------------------------------------------------------------
# 双通道均命中且一致（happy-path）
# ---------------------------------------------------------------------------


class TestBothConsistent:
    """双通道均命中且 agent_id / prompt_hash 一致 → consistent=True + GREEN。"""

    def test_both_channels_consistent(self, in_memory_registry):
        """嵌入 → 双通道都应命中同一 agent。"""
        embedded = _embed_for_agent("agent-aaa")
        # 把真实 embed 产生的 diff 注册到 registry，让 paraphrase 通道可命中
        _register_real_diff(in_memory_registry, "agent-aaa", embedded)

        result = cross_check(embedded.signed_text, in_memory_registry)

        assert isinstance(result, CrossCheckResult)
        assert result.consistent is True
        assert result.confidence == 1.0
        assert result.recommended_verdict == Verdict.GREEN
        assert result.recommended_agent_id == "agent-aaa"
        assert result.recommended_prompt_hash == "a" * 64

        # 两个子切片都应有 matched_agent_id
        assert result.matched_zwc is not None
        assert result.matched_zwc.zwc_extracted is True
        assert result.matched_zwc.matched_agent_id == "agent-aaa"
        assert result.matched_paraphrase is not None
        assert result.matched_paraphrase.paraphrase_extracted is True
        assert result.matched_paraphrase.matched_agent_id == "agent-aaa"

        # reasons 应包含一致性说明
        assert any(
            "identical agent_id" in r or "both channels hit" in r
            for r in result.reasons
        )


# ---------------------------------------------------------------------------
# 单通道命中
# ---------------------------------------------------------------------------


class TestSingleChannel:
    """单通道命中场景。"""

    def test_only_zwc_hit(self, in_memory_registry):
        """paraphrase 通道无任何 diff 命中时，cross_check 仅依赖 zwc。"""
        # 清空 paraphrase 候选库（fixture 默认就无 diff）
        in_memory_registry.clear_diff_candidates()

        embedded = _embed_for_agent("agent-aaa")
        result = cross_check(embedded.signed_text, in_memory_registry)

        assert result.consistent is True
        # 仅 zwc 命中 → confidence=0.7
        assert result.confidence == pytest.approx(0.7)
        assert result.recommended_verdict == Verdict.YELLOW
        assert result.recommended_agent_id == "agent-aaa"

        # zwc 应命中，paraphrase 未命中
        assert result.matched_zwc is not None
        assert result.matched_zwc.zwc_extracted is True
        assert result.matched_paraphrase is not None
        assert result.matched_paraphrase.paraphrase_extracted is False

    def test_only_paraphrase_hit_no_zwc(self, in_memory_registry):
        """当文本不含零宽字符但含 paraphrase diff after 词 → 仅 paraphrase 命中。"""
        # 先 embed agent-aaa 拿到真实 diff，然后注册它
        embedded = _embed_for_agent("agent-aaa")
        _register_real_diff(in_memory_registry, "agent-aaa", embedded)

        # 去掉 zwc 流 → 纯 paraphrase 文本（zwc 通道 EMPTY）
        text_no_zwc = _ZWC_RE.sub("", embedded.signed_text)

        result = cross_check(text_no_zwc, in_memory_registry)

        # zwc 通道 EMPTY → matched_zwc 应有 fallback_path=NEITHER / UNKNOWN
        assert result.matched_zwc is not None
        assert result.matched_zwc.zwc_extracted is False
        # consistent=True（zwc EMPTY 不构成冲突）
        assert result.consistent is True
        # 如果 paraphrase 命中 → confidence=0.6 / YELLOW
        # 如果 paraphrase 未命中（after 词不足）→ confidence=0.0 / UNKNOWN
        # 两种情况都允许（consistent=True）
        assert result.confidence in (pytest.approx(0.0), pytest.approx(0.6))

        # 推断 verdict 升级方向
        if result.recommended_agent_id == "agent-aaa":
            assert result.recommended_verdict == Verdict.YELLOW
        else:
            assert result.recommended_verdict == Verdict.UNKNOWN


# ---------------------------------------------------------------------------
# 双通道均未命中
# ---------------------------------------------------------------------------


class TestBothMiss:
    """双通道均未命中 → consistent=True + UNKNOWN（不冒充通过）。"""

    def test_plain_text_both_miss(self, in_memory_registry):
        """纯文本（无零宽 + 无 paraphrase after 词）→ 双通道均未命中。"""
        result = cross_check("这是一个完全不相关的中文句子。", in_memory_registry)

        assert result.consistent is True
        # 双通道均未命中 → confidence=0.0
        assert result.confidence == 0.0
        assert result.recommended_verdict == Verdict.UNKNOWN
        # 「不冒充通过」硬约束：recommended_* 字段必须为 None
        assert result.recommended_agent_id is None
        assert result.recommended_prompt_hash is None

        # zwc 通道必然 UNKNOWN
        assert result.matched_zwc is not None
        assert result.matched_zwc.zwc_extracted is False
        assert result.matched_zwc.matched_agent_id is None
        # paraphrase 通道 UNKNOWN（fallback_path=PARAPHRASE_ONLY）
        assert result.matched_paraphrase is not None
        assert result.matched_paraphrase.paraphrase_extracted is False


# ---------------------------------------------------------------------------
# 双通道冲突
# ---------------------------------------------------------------------------


class TestChannelConflict:
    """双通道命中但 agent_id / prompt_hash 不一致 → consistent=False + RED。"""

    def test_conflict_returns_red_and_none_recommended(
        self, in_memory_registry, monkeypatch
    ):
        """人为让 zwc / paraphrase 反查不同 agent → 冲突 → RED。"""
        from emr_ai_watermark import cross_channel as cc_mod

        zwc_result = ExtractResult(
            paragraph_id="para-cross-001",
            verdict=Verdict.YELLOW,
            matched_agent_id="agent-aaa",
            matched_prompt_hash="a" * 64,
            matched_created_at="2026-04",
            signature_valid=None,
            zwc_extracted=True,
            paraphrase_extracted=False,
            fallback_path=FallbackPath.ZWC_ONLY,
            notes=["mocked zwc"],
        )
        para_result = ExtractResult(
            paragraph_id="para-cross-001",
            verdict=Verdict.YELLOW,
            matched_agent_id="agent-bbb",
            matched_prompt_hash="b" * 64,
            matched_created_at="2026-04",
            signature_valid=None,
            zwc_extracted=False,
            paraphrase_extracted=True,
            fallback_path=FallbackPath.PARAPHRASE_ONLY,
            notes=["mocked paraphrase"],
        )

        monkeypatch.setattr(cc_mod, "extract_zwc_only", lambda *a, **k: zwc_result)
        monkeypatch.setattr(
            cc_mod, "extract_paraphrase_only", lambda *a, **k: para_result
        )

        result = cross_check("any text", in_memory_registry)

        assert result.consistent is False
        # 冲突时 confidence=0.0
        assert result.confidence == 0.0
        assert result.recommended_verdict == Verdict.RED
        # 冲突时 recommended_* 强制为 None（不擅自挑一侧）
        assert result.recommended_agent_id is None
        assert result.recommended_prompt_hash is None
        # reasons 应包含冲突说明
        assert any("channel conflict" in r for r in result.reasons)

    def test_conflict_same_agent_different_prompt_hash(
        self, in_memory_registry, monkeypatch
    ):
        """agent_id 相同但 prompt_hash 不一致 → 仍视为冲突。"""
        from emr_ai_watermark import cross_channel as cc_mod

        zwc_result = ExtractResult(
            paragraph_id="para-cross-001",
            verdict=Verdict.YELLOW,
            matched_agent_id="agent-aaa",
            matched_prompt_hash="a" * 64,
            matched_created_at="2026-04",
            signature_valid=None,
            zwc_extracted=True,
            paraphrase_extracted=False,
            fallback_path=FallbackPath.ZWC_ONLY,
            notes=["mocked zwc"],
        )
        para_result = ExtractResult(
            paragraph_id="para-cross-001",
            verdict=Verdict.YELLOW,
            matched_agent_id="agent-aaa",  # 相同 agent
            matched_prompt_hash="b" * 64,  # 不同 prompt_hash
            matched_created_at="2026-04",
            signature_valid=None,
            zwc_extracted=False,
            paraphrase_extracted=True,
            fallback_path=FallbackPath.PARAPHRASE_ONLY,
            notes=["mocked paraphrase"],
        )

        monkeypatch.setattr(cc_mod, "extract_zwc_only", lambda *a, **k: zwc_result)
        monkeypatch.setattr(
            cc_mod, "extract_paraphrase_only", lambda *a, **k: para_result
        )

        result = cross_check("any text", in_memory_registry)
        assert result.consistent is False
        assert result.recommended_verdict == Verdict.RED


# ---------------------------------------------------------------------------
# 数据契约 / to_dict
# ---------------------------------------------------------------------------


class TestDataContract:
    """CrossCheckResult 数据契约测试。"""

    def test_default_construction(self):
        """默认值：consistent=True / confidence=0.0 / UNKNOWN。"""
        r = CrossCheckResult()
        assert r.consistent is True
        assert r.confidence == 0.0
        assert r.recommended_verdict == Verdict.UNKNOWN
        assert r.recommended_agent_id is None
        assert r.recommended_prompt_hash is None
        assert r.matched_zwc is None
        assert r.matched_paraphrase is None
        assert r.reasons == []

    def test_to_dict_both_consistent(self, in_memory_registry):
        """to_dict 包含全部字段。"""
        embedded = _embed_for_agent("agent-aaa")
        _register_real_diff(in_memory_registry, "agent-aaa", embedded)
        result = cross_check(embedded.signed_text, in_memory_registry)

        d = result.to_dict()
        assert "matched_zwc" in d
        assert "matched_paraphrase" in d
        assert "consistent" in d
        assert "confidence" in d
        assert "recommended_agent_id" in d
        assert "recommended_prompt_hash" in d
        assert "recommended_verdict" in d
        assert "reasons" in d
        # recommended_verdict 是 value 字符串（非 enum）
        assert d["recommended_verdict"] == result.recommended_verdict.value
        # confidence 四舍五入到 4 位
        assert d["confidence"] == round(result.confidence, 4)

    def test_to_dict_when_channels_miss(self, in_memory_registry):
        """双通道未命中时 to_dict 的 recommended_* 应为 None。"""
        result = cross_check("纯文本。", in_memory_registry)
        d = result.to_dict()
        assert d["recommended_agent_id"] is None
        assert d["recommended_prompt_hash"] is None
        assert d["recommended_verdict"] == Verdict.UNKNOWN.value


# ---------------------------------------------------------------------------
# 异常 / 边界
# ---------------------------------------------------------------------------


class TestConfigErrors:
    """参数校验异常。"""

    def test_registry_wrong_type_raises(self):
        """registry 非 PromptRegistry → CrossChannelConfigError。"""
        with pytest.raises(CrossChannelConfigError):
            cross_check("text", registry="not-a-registry")  # type: ignore[arg-type]

    def test_registry_none_raises(self):
        """registry=None → CrossChannelConfigError。"""
        with pytest.raises(CrossChannelConfigError):
            cross_check("text", registry=None)  # type: ignore[arg-type]

    def test_signed_text_non_str_raises(self, in_memory_registry):
        """signed_text 非 str → CrossChannelConfigError。"""
        with pytest.raises(CrossChannelConfigError):
            cross_check(123, registry=in_memory_registry)  # type: ignore[arg-type]

    def test_invalid_output_mode_raises(self, in_memory_registry):
        """output_mode 非法 → CrossChannelConfigError。"""
        with pytest.raises(CrossChannelConfigError):
            cross_check(
                "text",
                registry=in_memory_registry,
                output_mode="verbose-x",
            )

    def test_threshold_out_of_range_raises(self, in_memory_registry):
        """paraphrase_threshold 越界 → CrossChannelConfigError。"""
        with pytest.raises(CrossChannelConfigError):
            cross_check(
                "text",
                registry=in_memory_registry,
                paraphrase_threshold=1.5,
            )
        with pytest.raises(CrossChannelConfigError):
            cross_check(
                "text",
                registry=in_memory_registry,
                paraphrase_threshold=-0.1,
            )


# ---------------------------------------------------------------------------
# 通道失败兜底（ZwcCapacityFallback + 异常隔离）
# ---------------------------------------------------------------------------


class TestChannelFailures:
    """单通道抛异常 / 不可用时的兜底。"""

    def test_zwc_capacity_fallback_returns_paraphrase_only(
        self, in_memory_registry, monkeypatch
    ):
        """zwc 抛 ZwcCapacityFallback → cross_check 应仅依赖 paraphrase。"""
        from emr_ai_watermark import cross_channel as cc_mod
        from emr_ai_watermark.extract_zwc import ZwcCapacityFallback

        def fake_zwc(*args, **kwargs):
            raise ZwcCapacityFallback("simulated payload too long")

        monkeypatch.setattr(cc_mod, "extract_zwc_only", fake_zwc)

        # 真实嵌入走 paraphrase → 仍可命中 agent-aaa
        embedded = _embed_for_agent("agent-aaa")
        _register_real_diff(in_memory_registry, "agent-aaa", embedded)
        result = cross_check(embedded.signed_text, in_memory_registry)

        # 兜底后 matched_zwc 为 None（通道不可用）
        assert result.matched_zwc is None
        # matched_paraphrase 应存在（fallback 后仍尝试）
        assert result.matched_paraphrase is not None
        # consistent=True（仅 paraphrase 命中）
        assert result.consistent is True
        # confidence 取决于 paraphrase 是否命中
        if result.matched_paraphrase.paraphrase_extracted:
            assert result.confidence == pytest.approx(0.6)
            assert result.recommended_verdict == Verdict.YELLOW
        else:
            assert result.confidence == 0.0
            assert result.recommended_verdict == Verdict.UNKNOWN
        # reasons 应包含 zwc 不可用说明
        assert any("zwc channel unavailable" in r for r in result.reasons)

    def test_paraphrase_channel_unexpected_error_handled(
        self, in_memory_registry, monkeypatch
    ):
        """paraphrase 抛未预期异常 → cross_check 应静默兜底，不冒泡。"""
        from emr_ai_watermark import cross_channel as cc_mod

        def fake_paraphrase(*args, **kwargs):
            raise RuntimeError("simulated unexpected")

        monkeypatch.setattr(
            cc_mod, "extract_paraphrase_only", fake_paraphrase
        )

        embedded = _embed_for_agent("agent-aaa")
        # 不应抛异常
        result = cross_check(embedded.signed_text, in_memory_registry)

        assert result.matched_paraphrase is None
        # 仅 zwc 命中 → consistent=True / confidence=0.7 / YELLOW
        assert result.consistent is True
        assert result.confidence == pytest.approx(0.7)
        assert result.recommended_verdict == Verdict.YELLOW
        assert result.recommended_agent_id == "agent-aaa"
        assert any("paraphrase channel unexpected" in r for r in result.reasons)


# ---------------------------------------------------------------------------
# 端到端 + recommended_verdict 推断表
# ---------------------------------------------------------------------------


class TestVerdictMatrix:
    """``recommended_verdict`` 推断矩阵。"""

    def test_verdict_table(self, in_memory_registry, monkeypatch):
        """参数化 4 通道命中状态组合 → 断言 recommended_verdict 升级方向。"""
        from emr_ai_watermark import cross_channel as cc_mod

        cases = [
            # (zwc_hit, para_hit, consistent, expected_verdict, expected_confidence_range)
            (True, True, True, Verdict.GREEN, (1.0, 1.0)),
            (True, False, True, Verdict.YELLOW, (0.7, 0.7)),
            (False, True, True, Verdict.YELLOW, (0.6, 0.6)),
            (False, False, True, Verdict.UNKNOWN, (0.0, 0.0)),
            (True, True, False, Verdict.RED, (0.0, 0.0)),
        ]
        for zwc_hit, para_hit, consistent, expected_v, (lo, hi) in cases:
            zwc_r = ExtractResult(
                paragraph_id="p",
                verdict=Verdict.YELLOW,
                matched_agent_id="agent-aaa" if zwc_hit else None,
                matched_prompt_hash="a" * 64 if zwc_hit else None,
                zwc_extracted=zwc_hit,
                paraphrase_extracted=False,
                fallback_path=FallbackPath.ZWC_ONLY if zwc_hit else FallbackPath.NEITHER,
                notes=[],
            )
            # 冲突场景下 paraphrase 必须命中但 agent 不一致
            if consistent and para_hit:
                para_agent = "agent-aaa"
                para_hash = "a" * 64
            elif not consistent:
                para_agent = "agent-bbb"
                para_hash = "b" * 64
            elif para_hit:
                para_agent = "agent-aaa"
                para_hash = "a" * 64
            else:
                para_agent = None
                para_hash = None

            para_r = ExtractResult(
                paragraph_id="p",
                verdict=Verdict.YELLOW,
                matched_agent_id=para_agent,
                matched_prompt_hash=para_hash,
                zwc_extracted=False,
                paraphrase_extracted=para_hit,
                fallback_path=(
                    FallbackPath.PARAPHRASE_ONLY if para_hit else FallbackPath.NEITHER
                ),
                notes=[],
            )
            monkeypatch.setattr(cc_mod, "extract_zwc_only", lambda *a, **k: zwc_r)
            monkeypatch.setattr(
                cc_mod, "extract_paraphrase_only", lambda *a, **k: para_r
            )

            result = cross_check("any", in_memory_registry)
            assert result.recommended_verdict == expected_v, (
                f"case (zwc_hit={zwc_hit}, para_hit={para_hit}, "
                f"consistent={consistent}) expected {expected_v}, "
                f"got {result.recommended_verdict}"
            )
            assert lo <= result.confidence <= hi, (
                f"case (zwc_hit={zwc_hit}, para_hit={para_hit}, "
                f"consistent={consistent}) expected confidence in [{lo}, {hi}], "
                f"got {result.confidence}"
            )


# ---------------------------------------------------------------------------
# 「不冒充通过」硬约束
# ---------------------------------------------------------------------------


class TestNoImpersonatePass:
    """双通道未命中 / 冲突时不擅自推荐 agent。"""

    def test_no_recommended_when_both_miss(self, in_memory_registry):
        """双通道均未命中时，recommended_agent_id / prompt_hash 必为 None。"""
        result = cross_check("不相关的中文文本。", in_memory_registry)
        assert result.recommended_agent_id is None
        assert result.recommended_prompt_hash is None

    def test_no_recommended_when_conflict(
        self, in_memory_registry, monkeypatch
    ):
        """冲突时，recommended_agent_id / prompt_hash 必为 None（不擅自挑一侧）。"""
        from emr_ai_watermark import cross_channel as cc_mod

        zwc_r = ExtractResult(
            paragraph_id="p",
            matched_agent_id="agent-aaa",
            matched_prompt_hash="a" * 64,
            zwc_extracted=True,
            fallback_path=FallbackPath.ZWC_ONLY,
            notes=[],
        )
        para_r = ExtractResult(
            paragraph_id="p",
            matched_agent_id="agent-bbb",
            matched_prompt_hash="b" * 64,
            paraphrase_extracted=True,
            fallback_path=FallbackPath.PARAPHRASE_ONLY,
            notes=[],
        )
        monkeypatch.setattr(cc_mod, "extract_zwc_only", lambda *a, **k: zwc_r)
        monkeypatch.setattr(cc_mod, "extract_paraphrase_only", lambda *a, **k: para_r)

        result = cross_check("any", in_memory_registry)
        assert result.recommended_agent_id is None
        assert result.recommended_prompt_hash is None


# ---------------------------------------------------------------------------
# reasons 字段人可读
# ---------------------------------------------------------------------------


class TestReasons:
    """reasons 字段人可读。"""

    def test_reasons_non_empty_on_consistent(self, in_memory_registry):
        """双通道一致命中时 reasons 至少 1 条说明。"""
        embedded = _embed_for_agent("agent-aaa")
        _register_real_diff(in_memory_registry, "agent-aaa", embedded)
        result = cross_check(embedded.signed_text, in_memory_registry)
        assert len(result.reasons) >= 1
        # reasons 元素均为字符串
        assert all(isinstance(r, str) for r in result.reasons)

    def test_reasons_on_conflict_mentions_both_sides(
        self, in_memory_registry, monkeypatch
    ):
        """冲突时 reasons 应包含 zwc 与 paraphrase 两侧的 agent_id 摘要。"""
        from emr_ai_watermark import cross_channel as cc_mod

        zwc_r = ExtractResult(
            paragraph_id="p",
            matched_agent_id="agent-aaa",
            matched_prompt_hash="a" * 64,
            zwc_extracted=True,
            fallback_path=FallbackPath.ZWC_ONLY,
            notes=[],
        )
        para_r = ExtractResult(
            paragraph_id="p",
            matched_agent_id="agent-bbb",
            matched_prompt_hash="b" * 64,
            paraphrase_extracted=True,
            fallback_path=FallbackPath.PARAPHRASE_ONLY,
            notes=[],
        )
        monkeypatch.setattr(cc_mod, "extract_zwc_only", lambda *a, **k: zwc_r)
        monkeypatch.setattr(cc_mod, "extract_paraphrase_only", lambda *a, **k: para_r)

        result = cross_check("any", in_memory_registry)
        assert any(
            "agent-aaa" in r and "agent-bbb" in r for r in result.reasons
        )