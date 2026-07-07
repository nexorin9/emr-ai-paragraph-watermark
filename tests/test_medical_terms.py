"""
tests/test_medical_terms.py

覆盖：
1. 词表桶容量：DRUGS ≥ 80 / LAB_TESTS ≥ 40 / IMAGING ≥ 30 / DIAGNOSES ≥ 50 / 总数 ≥ 200
2. is_protected：对 50 个抽样词 100% 命中
3. protect_span / restore_protected：完整 round-trip
4. protect_span 行为：占位符不互相覆盖 / 长词优先匹配 / 词表中无歧义 / 多桶术语并存
5. AMBIGUOUS_TERMS 接口返回结构正确
"""

from __future__ import annotations

import random

import pytest

from emr_ai_watermark.medical_terms import (
    COMMON_DIAGNOSES,
    DRUGS,
    IMAGING_PROCEDURES,
    LAB_TESTS,
    ProtectedSpan,
    bucket_of,
    is_protected,
    list_ambiguous,
    list_protected,
    protect_span,
    restore_protected,
)


# ---------------------------------------------------------------------------
# 1. 容量自检
# ---------------------------------------------------------------------------
class TestLexiconCapacity:
    def test_drugs_at_least_80(self):
        assert len(DRUGS) >= 80, f"DRUGS only has {len(DRUGS)} entries (need ≥80)"

    def test_lab_tests_at_least_40(self):
        assert len(LAB_TESTS) >= 40, f"LAB_TESTS only has {len(LAB_TESTS)} entries (need ≥40)"

    def test_imaging_at_least_30(self):
        assert len(IMAGING_PROCEDURES) >= 30, f"IMAGING_PROCEDURES only has {len(IMAGING_PROCEDURES)} entries (need ≥30)"

    def test_diagnoses_at_least_50(self):
        assert len(COMMON_DIAGNOSES) >= 50, f"COMMON_DIAGNOSES only has {len(COMMON_DIAGNOSES)} entries (need ≥50)"

    def test_total_at_least_200(self):
        all_terms = list_protected()
        assert len(all_terms) >= 200, f"only {len(all_terms)} unique terms (need ≥200)"

    def test_no_empty_terms(self):
        for bucket, terms in [
            ("DRUGS", DRUGS),
            ("LAB_TESTS", LAB_TESTS),
            ("IMAGING_PROCEDURES", IMAGING_PROCEDURES),
            ("COMMON_DIAGNOSES", COMMON_DIAGNOSES),
        ]:
            for t in terms:
                assert isinstance(t, str) and t.strip(), f"empty term in {bucket}"
                assert t == t.strip(), f"term has surrounding whitespace in {bucket}: {t!r}"

    def test_no_duplicate_terms_within_bucket(self):
        for bucket, terms in [
            ("DRUGS", DRUGS),
            ("LAB_TESTS", LAB_TESTS),
            ("IMAGING_PROCEDURES", IMAGING_PROCEDURES),
            ("COMMON_DIAGNOSES", COMMON_DIAGNOSES),
        ]:
            assert len(terms) == len(set(terms)), f"duplicate term in {bucket}"


# ---------------------------------------------------------------------------
# 2. is_protected 行为
# ---------------------------------------------------------------------------
class TestIsProtected:
    @pytest.mark.parametrize(
        "term",
        [
            "阿莫西林", "头孢曲松", "二甲双胍", "硝苯地平",
            "阿司匹林", "华法林", "利伐沙班",
            "白细胞计数", "血红蛋白", "C-反应蛋白", "丙氨酸氨基转移酶",
            "胸部CT平扫", "MRI增强", "心脏超声",
            "社区获得性肺炎", "2型糖尿病", "急性ST段抬高型心肌梗死",
            "高血压", "心力衰竭", "肝硬化",
        ],
    )
    def test_protected_true(self, term):
        assert is_protected(term), f"{term!r} should be protected"

    @pytest.mark.parametrize(
        "term",
        [
            "", "   ", "假词", "感冒药"  # "感冒药" 故意不在词表
            , "超高敏感度测试", "未收录", "abc",
        ],
    )
    def test_protected_false(self, term):
        assert not is_protected(term), f"{term!r} should NOT be protected"

    def test_random_50_terms_all_protected(self):
        """抽样 50 个术语逐个 is_protected 必须 True。"""
        rng = random.Random(20240707)
        all_terms = list_protected()
        sample = rng.sample(all_terms, 50)
        for term in sample:
            assert is_protected(term), f"{term!r} should be protected"

    def test_bucket_of_returns_correct_bucket(self):
        assert bucket_of("阿莫西林") == "DRUGS"
        assert bucket_of("白细胞计数") == "LAB_TESTS"
        assert bucket_of("胸部CT平扫") == "IMAGING_PROCEDURES"
        assert bucket_of("社区获得性肺炎") == "COMMON_DIAGNOSES"
        assert bucket_of("不存在的术语") is None


# ---------------------------------------------------------------------------
# 3. protect_span / restore_protected round-trip
# ---------------------------------------------------------------------------
class TestProtectRestoreRoundTrip:
    @pytest.mark.parametrize(
        "text",
        [
            "患者诊断社区获得性肺炎，胸部CT平扫未见明显异常。",
            "白细胞计数偏高，C-反应蛋白升高。",
            "予阿莫西林克拉维酸钾经验性抗感染治疗。",
            "2型糖尿病合并高血压，目前血糖控制欠佳。",
            "心脏超声示左心室舒张功能减低，建议心脏MRI增强评估。",
            "无痛，无活动性出血，今日无特殊。",  # 不含术语
            "术后复查血常规与肝肾功能，监测血红蛋白与白蛋白变化。",
            "1. 完善胸部CT平扫。 2. 监测生命体征。",
            "予硝苯地平缓释片控制血压，监测血钾。",
            "G试验阴性，结核感染T细胞检测阴性。",
        ],
    )
    def test_round_trip(self, text):
        masked, spans = protect_span(text)
        restored = restore_protected(masked, spans)
        assert restored == text, (
            f"round-trip mismatch:\n  text     = {text!r}\n"
            f"  masked   = {masked!r}\n"
            f"  restored = {restored!r}"
        )

    def test_empty_text(self):
        masked, spans = protect_span("")
        assert masked == ""
        assert spans == []
        assert restore_protected("", []) == ""

    def test_text_without_terms(self):
        text = "今日患者一般状况可，无发热、咳嗽、胸闷。"
        masked, spans = protect_span(text)
        assert masked == text
        assert spans == []

    def test_protected_span_attributes(self):
        text = "予阿莫西林治疗。"
        masked, spans = protect_span(text)
        assert len(spans) == 1
        s = spans[0]
        assert isinstance(s, ProtectedSpan)
        assert text[s.start:s.end] == s.original == "阿莫西林"

    def test_multiple_spans_in_order(self):
        text = "予阿莫西林与二甲双胍联合治疗。"
        masked, spans = protect_span(text)
        assert [s.original for s in spans] == ["阿莫西林", "二甲双胍"]
        for s in spans:
            assert text[s.start:s.end] == s.original


# ---------------------------------------------------------------------------
# 4. 边界 / 匹配优先级
# ---------------------------------------------------------------------------
class TestMatchPriority:
    def test_longest_match_first(self):
        """长词应优先匹配，例如 '阿莫西林克拉维酸钾' 应整体命中而非仅命中 '阿莫西林'。"""
        text = "予阿莫西林克拉维酸钾口服。"
        masked, spans = protect_span(text)
        assert len(spans) == 1
        assert spans[0].original == "阿莫西林克拉维酸钾"
        restored = restore_protected(masked, spans)
        assert restored == text

    def test_same_term_multiple_occurrences_each_numbered(self):
        text = "白细胞计数偏高，复查白细胞计数仍高。"
        masked, spans = protect_span(text)
        assert len(spans) == 2
        assert spans[0].original == "白细胞计数"
        assert spans[1].original == "白细胞计数"
        # 占位符不互相覆盖
        assert masked.count("__PROTECTED_LAB_TESTS_1__") == 1
        assert masked.count("__PROTECTED_LAB_TESTS_2__") == 1
        restored = restore_protected(masked, spans)
        assert restored == text

    def test_placeholders_distinct_across_buckets(self):
        """不同桶的第 1 个占位符应互不冲突（不同 bucket 名隔离）。"""
        text = "阿莫西林 + 白细胞计数 + 胸部CT平扫 + 社区获得性肺炎"
        masked, spans = protect_span(text)
        # 4 个不同桶术语 → 4 个不同的 PROTECTED_*_1__
        for bucket in ("DRUGS", "LAB_TESTS", "IMAGING_PROCEDURES", "COMMON_DIAGNOSES"):
            assert f"__PROTECTED_{bucket}_1__" in masked
        restored = restore_protected(masked, spans)
        assert restored == text

    def test_overlapping_terms_pick_longest(self):
        """'胸部CT平扫' 和 '胸部'（后者不在词表）若同时出现，长词优先。"""
        # 这里没有短词 '胸部' 在词表，因此只需确认 '胸部CT平扫' 命中且不被打断
        text = "胸部CT平扫示左肺上叶结节。"
        masked, spans = protect_span(text)
        assert [s.original for s in spans] == ["胸部CT平扫"]
        restored = restore_protected(masked, spans)
        assert restored == text

    def test_terms_at_text_boundaries(self):
        text = "白细胞计数"
        masked, spans = protect_span(text)
        assert masked == "__PROTECTED_LAB_TESTS_1__"
        assert restore_protected(masked, spans) == text


# ---------------------------------------------------------------------------
# 5. 歧义词接口
# ---------------------------------------------------------------------------
class TestAmbiguous:
    def test_ambiguous_returns_list(self):
        am = list_ambiguous()
        assert isinstance(am, list)
        for entry in am:
            assert isinstance(entry, tuple)
            assert len(entry) == 2
            term, _notes = entry
            assert isinstance(term, str)
            assert term  # non-empty

    def test_ambiguous_entries_have_protected_term(self):
        """接口内列出的歧义词应仍受保护（is_protected True）。"""
        for term, _notes in list_ambiguous():
            assert is_protected(term)


# ---------------------------------------------------------------------------
# 6. 集成：模拟 paraphrase 阶段不会替换 masked 区
# ---------------------------------------------------------------------------
class TestParaphraseIntegrationContract:
    def test_placeholders_are_ascii_and_not_chinese(self):
        """占位符必须为 ASCII，避免 paraphrase 通道误识为可改写文本。"""
        text = "阿莫西林 + 白细胞计数 + 2型糖尿病"
        masked, spans = protect_span(text)
        assert masked.isascii(), f"masked text contains non-ASCII: {masked!r}"
        assert "__PROTECTED_" in masked

    def test_placeholder_is_not_a_protected_term(self):
        """占位符本身不应被识别为医学术语（避免递归）。"""
        text = "阿莫西林"
        masked, spans = protect_span(text)
        # masked 不应再被 is_protected 命中（占位符纯 ASCII）
        for chunk in masked.split("__"):
            if not chunk:
                continue
            assert not is_protected(chunk), f"placeholder fragment {chunk!r} should not be protected"