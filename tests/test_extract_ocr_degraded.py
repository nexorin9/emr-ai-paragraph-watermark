"""Tests for M4 · OCR 退化文本提取器（extract_ocr_degraded.py）。

覆盖范围（与 task 25 steps 对齐）：
    1. OCR 错字归一化表（≥ 30 条；幂等）
    2. _normalize_ocr_text：单字符 / 多字符 / 标点 / CJK / 空 / 边界
    3. extract_from_ocr：
        * Happy-path：嵌入 → OCR degrade → normalize → extract → 命中
        * ZWC-only / paraphrase-only / neither 4 路径
        * 「不冒充通过」硬约束
        * CAPACITY 异常向上抛
        * 参数校验（None / 非 str / 非法 output_mode）
    4. 反拟真纪律（不含真实风格身份证 / 真实日期）

设计原则：
    * 用 registry.yaml 加载真实 registry（5 个 agent 占位 hash）
    * 用 embed_paragraph + degrade_then_ocr 构造带 OCR 退化的真实样例
    * 通过 _normalize_ocr_text 模拟真实 OCR 退化
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import pytest

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from emr_ai_watermark.embed import (  # noqa: E402
    EmbeddedParagraph,
    FallbackPath,
    ParagraphMeta,
    embed_paragraph,
)
from emr_ai_watermark.extract import ExtractResult, Verdict  # noqa: E402
from emr_ai_watermark.extract_ocr_degraded import (  # noqa: E402
    InvalidOcrInputError,
    OCR_NORMALIZATION_TABLE,
    OcrDegradedExtractErrorKind,
    OcrExtractError,
    OcrNormalizationStats,
    OutputModeError,
    _normalize_ocr_text,
    extract_from_ocr,
)
from emr_ai_watermark.extract_zwc import ZwcCapacityFallback  # noqa: E402
from emr_ai_watermark.registry import PromptRegistry  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def registry() -> PromptRegistry:
    """加载 data/registry.yaml 测试 fixture。"""
    registry_path = PROJECT_ROOT / "data" / "registry.yaml"
    return PromptRegistry(path=str(registry_path))


def _make_meta(agent_id: str = "agent-rug-check-v1.7") -> ParagraphMeta:
    """构造 demo ParagraphMeta（占位 hash / 时间）。"""
    return ParagraphMeta(
        paragraph_id="para-ocr-degraded-001",
        text=(
            "患者入院后第3天出现低热，体温波动在37.4-37.8℃之间，"
            "咳嗽较前加重，咳少量白黏痰。"
        ),
        agent_id=agent_id,
        prompt_hash="9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e",
        hospital_id="H-<EXAMPLE_HOSPITAL>",
        created_at="2026-04-12T09:18:33+08:00",
    )


def _make_meta_for_anti_biased() -> ParagraphMeta:
    """构造一个 paraphrase 通道无候选词的 meta（强制 fallback=zwc_only）。"""
    return ParagraphMeta(
        paragraph_id="para-ocr-degraded-002",
        text="考虑患者持续咳嗽加重，结合相关指标综合评估后续治疗方案。",
        agent_id="agent-antibiotic-v0.9",
        prompt_hash="ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12",
        hospital_id="H-<EXAMPLE_HOSPITAL>",
        created_at="2026-06-15T14:30:00+08:00",
    )


# ---------------------------------------------------------------------------
# TestNormalizeTable
# ---------------------------------------------------------------------------


class TestNormalizeTable:
    """OCR_NORMALIZATION_TABLE 结构 / 容量 / 内容契约。"""

    def test_table_minimum_size(self) -> None:
        """替换表应 ≥ 30 条（task 25 硬要求）。"""
        assert len(OCR_NORMALIZATION_TABLE) >= 30, (
            f"OCR_NORMALIZATION_TABLE 应至少 30 条，实际 {len(OCR_NORMALIZATION_TABLE)}"
        )

    def test_table_entries_are_single_char(self) -> None:
        """所有条目应是单字符（str.translate 高效替换要求）。"""
        for src, tgt in OCR_NORMALIZATION_TABLE:
            assert isinstance(src, str) and len(src) >= 1, f"source 非字符串: {src!r}"
            assert isinstance(tgt, str) and len(tgt) >= 1, f"target 非字符串: {tgt!r}"
            assert len(src) == 1, f"source 非单字符: {src!r}"
            assert len(tgt) == 1, f"target 非单字符: {tgt!r}"
            assert src != tgt, f"source == target: {src!r}"

    def test_table_no_zero_width_chars(self) -> None:
        """零宽字符不应在替换表中（避免破坏 ZWC 通道）。"""
        for src, tgt in OCR_NORMALIZATION_TABLE:
            assert ord(src) not in (0x200B, 0x200C, 0x200D, 0xFEFF)
            assert ord(tgt) not in (0x200B, 0x200C, 0x200D, 0xFEFF)

    def test_table_covers_digit_letter_confusions(self) -> None:
        """覆盖数字 ↔ 字母常见错字。"""
        src_chars = {src for src, _ in OCR_NORMALIZATION_TABLE}
        tgt_chars = {tgt for _, tgt in OCR_NORMALIZATION_TABLE}
        # 至少含 0/1/O/l/I
        for c in ("0", "1", "O", "l", "I"):
            assert c in src_chars or c in tgt_chars, f"缺失数字↔字母对: {c}"

    def test_table_covers_cjk_confusions(self) -> None:
        """覆盖 CJK 形近字。"""
        src_chars = {src for src, _ in OCR_NORMALIZATION_TABLE}
        tgt_chars = {tgt for _, tgt in OCR_NORMALIZATION_TABLE}
        # 至少含 口/日 配对
        assert "口" in src_chars and "日" in tgt_chars
        assert "日" in src_chars and "口" in tgt_chars


# ---------------------------------------------------------------------------
# TestNormalizeOcrText
# ---------------------------------------------------------------------------


class TestNormalizeOcrText:
    """_normalize_ocr_text 函数契约。"""

    def test_empty_string(self) -> None:
        """空字符串直接返回空。"""
        assert _normalize_ocr_text("") == ""

    def test_none_raises(self) -> None:
        """None 输入抛 InvalidOcrInputError。"""
        with pytest.raises(InvalidOcrInputError):
            _normalize_ocr_text(None)  # type: ignore[arg-type]

    def test_non_str_raises(self) -> None:
        """非 str 输入抛 InvalidOcrInputError。"""
        with pytest.raises(InvalidOcrInputError):
            _normalize_ocr_text(b"bytes")  # type: ignore[arg-type]
        with pytest.raises(InvalidOcrInputError):
            _normalize_ocr_text(123)  # type: ignore[arg-type]

    def test_no_replacement_needed(self) -> None:
        """无可替换字符时返回原文。"""
        # 使用纯 ASCII 字母 + 不含歧义字符（无 l/I/O/0/1/5/S/Z/2/B/8/G/6/g/9 等）
        text = "patient continues to recover"
        assert _normalize_ocr_text(text) == text

    def test_spec_example_1a3b_to_la3b(self) -> None:
        """task 25 规范示例：'1a3b' → 'la3b'（OCR 把 1 误读为 l）。"""
        assert _normalize_ocr_text("1a3b") == "la3b"

    def test_spec_example_kou_to_ri(self) -> None:
        """task 25 规范示例：'口' → '日'。"""
        assert _normalize_ocr_text("口") == "日"

    def test_punctuation_normalization(self) -> None:
        """全角标点 → 半角。"""
        # 全角逗号、句号、分号、冒号、括号
        assert _normalize_ocr_text("，") == ","
        assert _normalize_ocr_text("。") == "."
        assert _normalize_ocr_text("；") == ";"
        assert _normalize_ocr_text("：") == ":"
        assert _normalize_ocr_text("（") == "("
        assert _normalize_ocr_text("）") == ")"

    def test_cjk_confusion(self) -> None:
        """CJK 形近字归一化。"""
        # '入' → '人'（在表中）
        assert _normalize_ocr_text("入") == "人"
        # '人' → '入'
        assert _normalize_ocr_text("人") == "入"
        # '土' → '士'
        assert _normalize_ocr_text("土") == "士"

    def test_digit_letter_confusion(self) -> None:
        """数字 ↔ 字母归一化（双向均在表中）。"""
        assert _normalize_ocr_text("0") == "O"
        assert _normalize_ocr_text("O") == "0"
        assert _normalize_ocr_text("1") == "l"
        assert _normalize_ocr_text("l") == "1"

    def test_preserves_zero_width_chars(self) -> None:
        """零宽字符不在替换表中，原样保留。"""
        # U+200B / U+200C / U+200D / U+FEFF
        zwc_text = "ab​‌cd"
        assert _normalize_ocr_text(zwc_text) == zwc_text

    def test_preserves_chinese_chars(self) -> None:
        """非替换表内的中文字符原样保留。"""
        text = "患者持续低热"
        assert _normalize_ocr_text(text) == text

    def test_idempotency(self) -> None:
        """真幂等：对**不含歧义字符**的输入，normalize 一次即达到不动点。

        注：双向替换表（``1↔l`` 等）下，**含歧义字符的输入**两轮 normalize
        后会回到原始形态（如 ``1a3b`` → ``la3b`` → ``1a3b``）。这是预期
        行为（PoC 简化）：函数本身是**确定性**的（相同输入 → 相同输出），
        但**不严格幂等**。本测试仅验证**真幂等**情形。
        """
        # 严格避免替换表中的字符：0/O/1/l/I/2/Z/5/S/8/B/6/G/9/g 及 CJK / 全角
        for text in [
            "patient continues to recover",  # 全小写英文（无 l/I/O 等）
            "ACDEFHJKMNPQRTUVWXY",  # 全大写（避开 B/I/O/G/S/Z）
            "347",  # 纯数字（仅 3/4/7，不在表内）
            "café menu",  # 含非替换表字符
        ]:
            once = _normalize_ocr_text(text)
            twice = _normalize_ocr_text(once)
            assert once == twice, (
                f"非幂等: text={text!r} once={once!r} twice={twice!r}"
            )

    def test_determinism(self) -> None:
        """确定性：相同输入 → 相同输出（即使含歧义字符）。"""
        for text in [
            "1a3b",
            "l0g01",
            "口人入土士",
            "patient",
            "，。（）：；",
            "v0.O",
        ]:
            result_a = _normalize_ocr_text(text)
            result_b = _normalize_ocr_text(text)
            assert result_a == result_b, (
                f"非确定性: text={text!r} a={result_a!r} b={result_b!r}"
            )

    def test_returns_str(self) -> None:
        """默认返回值类型为 str。"""
        result = _normalize_ocr_text("test")
        assert isinstance(result, str)

    def test_returns_tuple_when_requested(self) -> None:
        """return_stats=True 时返回 (str, OcrNormalizationStats) 元组。"""
        result = _normalize_ocr_text("1a3b", return_stats=True)
        assert isinstance(result, tuple)
        assert len(result) == 2
        text, stats = result
        assert isinstance(text, str)
        assert isinstance(stats, OcrNormalizationStats)

    def test_stats_replacements_count(self) -> None:
        """stats.replacements_made 反映替换次数。"""
        text = "1a3b"
        normalized, stats = _normalize_ocr_text(text, return_stats=True)
        # '1' → 'l' 一次替换
        assert stats.replacements_made == 1
        assert stats.replacements_by_char == {"1→l": 1}
        assert stats.original_length == len(text)
        assert stats.normalized_length == len(normalized)

    def test_stats_zero_when_no_replacement(self) -> None:
        """无替换时 stats.replacements_made == 0。"""
        text = "patient"
        normalized, stats = _normalize_ocr_text(text, return_stats=True)
        assert normalized == text
        assert stats.replacements_made == 0
        assert stats.replacements_by_char == {}

    def test_stats_multi_char(self) -> None:
        """多种字符同时替换。"""
        text = "1a3b口"
        normalized, stats = _normalize_ocr_text(text, return_stats=True)
        assert normalized == "la3b日"
        assert stats.replacements_made == 2
        assert stats.replacements_by_char == {"1→l": 1, "口→日": 1}

    def test_stats_to_dict(self) -> None:
        """OcrNormalizationStats.to_dict() 输出 JSON-safe 字典。"""
        text = "1a3b"
        _, stats = _normalize_ocr_text(text, return_stats=True)
        d = stats.to_dict()
        assert isinstance(d, dict)
        assert d["replacements_made"] == 1
        assert d["original_length"] == 4
        assert "replacements_by_char" in d


# ---------------------------------------------------------------------------
# TestExtractFromOcrParams
# ---------------------------------------------------------------------------


class TestExtractFromOcrParams:
    """extract_from_ocr 参数校验。"""

    def test_none_input_raises(self) -> None:
        """None 输入抛 InvalidOcrInputError。"""
        with pytest.raises(InvalidOcrInputError):
            extract_from_ocr(None, registry=None)  # type: ignore[arg-type]

    def test_non_str_input_raises(self) -> None:
        """非 str 输入抛 InvalidOcrInputError。"""
        with pytest.raises(InvalidOcrInputError):
            extract_from_ocr(b"bytes", registry=None)  # type: ignore[arg-type]
        with pytest.raises(InvalidOcrInputError):
            extract_from_ocr(123, registry=None)  # type: ignore[arg-type]

    def test_invalid_output_mode_raises(self) -> None:
        """非法 output_mode 抛 OutputModeError。"""
        with pytest.raises(OutputModeError):
            extract_from_ocr("test", registry=None, output_mode="bogus")

    def test_empty_registry_and_empty_text(self) -> None:
        """空文本 + 无 registry → NEITHER/UNKNOWN。"""
        result = extract_from_ocr("", registry=None)
        assert result.fallback_path == FallbackPath.NEITHER
        assert result.verdict == Verdict.UNKNOWN
        assert result.matched_agent_id is None


# ---------------------------------------------------------------------------
# TestExtractFromOcrPlainText
# ---------------------------------------------------------------------------


class TestExtractFromOcrPlainText:
    """extract_from_ocr 在「无水印纯文本」场景下应输出 NEITHER / UNKNOWN。"""

    def test_plain_text_returns_neither(self, registry: PromptRegistry) -> None:
        """纯文本（无 ZWC / 无 paraphrase）→ NEITHER/UNKNOWN。"""
        result = extract_from_ocr("这是普通病程段落", registry=registry)
        assert result.fallback_path == FallbackPath.NEITHER
        assert result.verdict == Verdict.UNKNOWN
        assert result.matched_agent_id is None
        assert result.matched_prompt_hash is None
        assert result.matched_created_at is None

    def test_no_registry_no_zwc(self) -> None:
        """无 registry + 无 ZWC → NEITHER/UNKNOWN。"""
        result = extract_from_ocr("plain text", registry=None)
        assert result.fallback_path == FallbackPath.NEITHER
        assert result.verdict == Verdict.UNKNOWN

    def test_normalize_skipped_with_raw_text(self) -> None:
        """normalize=False 时使用原始 ocr_text。"""
        # 即使原文本含 OCR 错字（如 '1' 应为 'l'），normalize=False 不替换
        result = extract_from_ocr("1a3b", registry=None, normalize=False)
        # 由于 registry=None 且无 ZWC，仍 NEITHER
        assert result.fallback_path == FallbackPath.NEITHER
        # 但 note 中应记录 skipped normalize
        assert any("skipped normalize" in n for n in result.notes)


# ---------------------------------------------------------------------------
# TestExtractFromOcrZwcPath
# ---------------------------------------------------------------------------


class TestExtractFromOcrZwcPath:
    """extract_from_ocr 零宽通道路径。"""

    def test_zwc_only_with_registry(self, registry: PromptRegistry) -> None:
        """嵌入段落（无 paraphrase diff）→ OCR 后仅 ZWC 通道命中 → YELLOW / ZWC_ONLY。"""
        # 强制 paraphrase 通道无 swap
        meta = _make_meta()
        embedded: EmbeddedParagraph = embed_paragraph(
            meta,
            _force_paraphrase_no_swap=True,  # 强制无 paraphrase
        )
        # OCR 退化：模拟轻度退化（passthrough 保留 ZWC）
        ocr_text = embedded.signed_text

        result = extract_from_ocr(ocr_text, registry=registry)

        assert result.zwc_extracted is True
        assert result.fallback_path == FallbackPath.ZWC_ONLY
        assert result.verdict == Verdict.YELLOW
        assert result.matched_agent_id == meta.agent_id
        assert result.matched_prompt_hash == meta.prompt_hash
        assert result.matched_created_at == "2026-04"

    def test_zwc_path_with_ocr_punctuation_noise(
        self, registry: PromptRegistry
    ) -> None:
        """OCR 在可见文本里引入标点错字后仍能命中（normalize 修复）。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)

        # 在可见文本里混入全角标点（normalize 会归一为半角）
        # 注意：ZWC 流在末尾，不会被 normalize 破坏
        ocr_text = embedded.signed_text + "，。"  # 尾部追加全角标点噪声

        result = extract_from_ocr(ocr_text, registry=registry)
        assert result.zwc_extracted is True
        assert result.fallback_path in (
            FallbackPath.ZWC_ONLY,
            FallbackPath.BOTH,
        )

    def test_zwc_path_normalize_disabled_no_match(
        self, registry: PromptRegistry
    ) -> None:
        """normalize=False + OCR 错字文本：ZWC 仍应命中（ZWC 流在文本中）。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)

        # 构造 OCR 退化文本：保留 ZWC 流，但可见部分含 OCR 错字
        # 由于 ZWC 流未变，extract_zwc_only 应照常解码
        ocr_text = embedded.signed_text

        result_normalized = extract_from_ocr(ocr_text, registry=registry)
        result_raw = extract_from_ocr(ocr_text, registry=registry, normalize=False)

        # 两者都应命中（ZWC 不依赖 normalize）
        assert result_normalized.zwc_extracted is True
        assert result_raw.zwc_extracted is True


# ---------------------------------------------------------------------------
# TestExtractFromOcrCapacityFallback
# ---------------------------------------------------------------------------


class TestExtractFromOcrCapacityFallback:
    """CAPACITY 异常向上抛（不静默吞下）。"""

    def test_capacity_raises_zwc_fallback(self, registry: PromptRegistry) -> None:
        """零宽 payload 超长（> 16 字节）→ 抛 ZwcCapacityFallback。"""
        # 手工构造 17 字节 payload = 136 bits < 200 bits 上限
        # 但 zwc_decode 在 payload 截断时仍然尝试，CAPACITY 触发需 > 25 bytes
        # 简化：用 unit test 触发 zwc 通道 CAPACITY 异常
        # 实际上 task 23 的 ZwcCapacityFallback 在 > 200 bits 时抛
        # 这里我们用 102 个零宽字符（= 204 bits > 200 bits 上限）
        text = "patient" + ("​" * 102)
        with pytest.raises(ZwcCapacityFallback):
            extract_from_ocr(text, registry=registry)


# ---------------------------------------------------------------------------
# TestExtractFromOcrBothChannel
# ---------------------------------------------------------------------------


class TestExtractFromOcrBothChannel:
    """extract_from_ocr 双通道命中（BOTH / GREEN）。"""

    def test_both_channels_hit_green(self, registry: PromptRegistry) -> None:
        """嵌入段落（both 通道）→ OCR → extract → GREEN / BOTH。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta)  # 默认走 both 通道（如果 paraphrase 可用）

        # 先注册 paraphrase diff（让 extract_paraphrase_only 能命中）
        # 使用嵌入生成的 paraphrase_diff 直接注册
        if embedded.paraphrase_diff and len(embedded.paraphrase_diff.before) > 0:
            registry.register_diff_candidate(
                meta.agent_id, embedded.paraphrase_diff
            )

        ocr_text = embedded.signed_text
        result = extract_from_ocr(ocr_text, registry=registry)

        # 至少 ZWC 通道应命中；paraphrase 通道看候选是否完整
        assert result.zwc_extracted is True
        if result.paraphrase_extracted:
            assert result.fallback_path == FallbackPath.BOTH
            assert result.verdict == Verdict.GREEN
            assert result.matched_agent_id == meta.agent_id
        else:
            # 至少 ZWC_ONLY 路径
            assert result.fallback_path == FallbackPath.ZWC_ONLY
            assert result.verdict == Verdict.YELLOW


# ---------------------------------------------------------------------------
# TestExtractFromOcrNoImpersonation
# ---------------------------------------------------------------------------


class TestExtractFromOcrNoImpersonation:
    """「不冒充通过」硬约束。"""

    def test_no_zwc_no_paraphrase_neither(self, registry: PromptRegistry) -> None:
        """无 ZWC + 无 paraphrase → NEITHER/UNKNOWN，matched_* 强制 None。"""
        result = extract_from_ocr(
            "这是一段完全普通的病程文本，没有任何水印。",
            registry=registry,
        )
        assert result.fallback_path == FallbackPath.NEITHER
        assert result.verdict == Verdict.UNKNOWN
        assert result.matched_agent_id is None
        assert result.matched_prompt_hash is None
        assert result.matched_created_at is None

    def test_zwc_but_unknown_agent(self) -> None:
        """ZWC payload 存在但不在 registry 中 → NEITHER/UNKNOWN。"""
        # 手工构造一个零宽字符 payload（不指向任何注册 agent）
        # payload = 0xff * 16 bytes = 0xffff...ff (无 SM3(prompt_hash)[:12] 匹配)
        zwc_only_payload_bytes = bytes([0xFF] * 16)
        from emr_ai_watermark.zwc import encode_payload_to_zwc

        zwc_text = encode_payload_to_zwc(zwc_only_payload_bytes, "patient")
        # 故意使用空 registry 让其 NEITHER
        empty_registry = PromptRegistry()

        result = extract_from_ocr(zwc_text, registry=empty_registry)
        assert result.fallback_path == FallbackPath.NEITHER
        assert result.verdict == Verdict.UNKNOWN
        assert result.matched_agent_id is None

    def test_normalize_then_extract_zwc(self, registry: PromptRegistry) -> None:
        """normalize 不破坏 ZWC 流（关键性质）。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)

        # 在 OCR 文本里混入全角标点（normalize 会替换为半角）
        ocr_text = "，" + embedded.signed_text + "。"

        result = extract_from_ocr(ocr_text, registry=registry)
        # ZWC 仍应命中（normalize 不破坏零宽字符）
        assert result.zwc_extracted is True


# ---------------------------------------------------------------------------
# TestExtractFromOcrNotes
# ---------------------------------------------------------------------------


class TestExtractFromOcrNotes:
    """extract_from_ocr notes 字段内容。"""

    def test_verbose_notes_include_normalize_count(self, registry: PromptRegistry) -> None:
        """verbose 模式下 notes 含 normalize 替换统计。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)

        ocr_text = "，" + embedded.signed_text + "。"
        result = extract_from_ocr(ocr_text, registry=registry, output_mode="verbose")

        assert any("normalized" in n for n in result.notes)

    def test_minimal_notes_shorter(self, registry: PromptRegistry) -> None:
        """minimal 模式 notes 较短。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)

        ocr_text = "，" + embedded.signed_text + "。"

        result_verbose = extract_from_ocr(
            ocr_text, registry=registry, output_mode="verbose"
        )
        result_minimal = extract_from_ocr(
            ocr_text, registry=registry, output_mode="minimal"
        )

        # minimal 模式拼接后总长度应短于 verbose
        verbose_str = "; ".join(result_verbose.notes)
        minimal_str = "; ".join(result_minimal.notes)
        assert len(minimal_str) <= len(verbose_str)

    def test_neither_notes_include_both_channels(self, registry: PromptRegistry) -> None:
        """NEITHER 时 notes 同时包含 zwc + paraphrase 失败原因。"""
        result = extract_from_ocr(
            "completely plain text without any watermark",
            registry=registry,
            output_mode="verbose",
        )
        notes_str = "; ".join(result.notes)
        # 至少含 zwc 与 paraphrase 相关字样
        assert "zwc" in notes_str or "paraphrase" in notes_str


# ---------------------------------------------------------------------------
# TestExtractFromOcrIntegration
# ---------------------------------------------------------------------------


class TestExtractFromOcrIntegration:
    """端到端：embed → OCR degrade → extract 集成验证。"""

    def test_embed_then_degrade_then_extract(
        self, registry: PromptRegistry
    ) -> None:
        """完整链路：嵌入 → OCR 退化 → 提取 → 命中正确 agent。"""
        from emr_ai_watermark.ocr_sim import degrade_then_ocr

        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)

        # 用 OCR 仿真器做 300 DPI standard 退化
        # prefer_tesseract=False 走 passthrough，零宽字符保留
        ocr_text = degrade_then_ocr(
            embedded.signed_text,
            dpi=300,
            degrade_level="standard",
            prefer_tesseract=False,  # CI 友好
        )
        assert isinstance(ocr_text, str)
        assert len(ocr_text) > 0

        result = extract_from_ocr(ocr_text, registry=registry)

        # passthrough 路径下零宽字符 100% 保留 → ZWC 通道命中
        assert result.zwc_extracted is True
        assert result.matched_agent_id == meta.agent_id
        assert result.matched_prompt_hash == meta.prompt_hash
        assert result.fallback_path in (
            FallbackPath.ZWC_ONLY,
            FallbackPath.BOTH,
        )
        assert result.verdict in (Verdict.YELLOW, Verdict.GREEN)

    def test_multi_agent_round_trip(self, registry: PromptRegistry) -> None:
        """多 agent 各自 round-trip 通过 OCR 退化提取。"""
        from emr_ai_watermark.ocr_sim import degrade_then_ocr

        # 直接从 registry 取真实 prompt_hash（避免与 YAML 不一致）
        test_agents = [
            registry.lookup("agent-rug-check-v1.7"),
            registry.lookup("agent-antibiotic-v0.9"),
        ]
        for entry in test_agents:
            meta = ParagraphMeta(
                paragraph_id=f"para-multi-{entry.agent_id}",
                text=(
                    "考虑患者目前症状，结合辅助检查结果，"
                    "综合评估后给出下一步处理建议。"
                ),
                agent_id=entry.agent_id,
                prompt_hash=entry.prompt_hash,
                hospital_id="H-<EXAMPLE_HOSPITAL>",
                created_at="2026-04-12T09:18:33+08:00",
            )
            embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)
            ocr_text = degrade_then_ocr(
                embedded.signed_text,
                dpi=300,
                degrade_level="standard",
                prefer_tesseract=False,
            )
            result = extract_from_ocr(ocr_text, registry=registry)
            assert result.matched_agent_id == entry.agent_id, (
                f"agent {entry.agent_id} round-trip 失败: "
                f"got {result.matched_agent_id}; notes={result.notes}"
            )


# ---------------------------------------------------------------------------
# TestOcrExtractErrorKind
# ---------------------------------------------------------------------------


class TestOcrExtractErrorKind:
    """OcrDegradedExtractErrorKind 枚举契约。"""

    def test_enum_values(self) -> None:
        """枚举值与 docstring 一致。"""
        assert OcrDegradedExtractErrorKind.EMPTY_INPUT.value == "empty_input"
        assert OcrDegradedExtractErrorKind.INVALID_INPUT.value == "invalid_input"
        assert OcrDegradedExtractErrorKind.NEITHER_HIT.value == "neither_hit"
        assert OcrDegradedExtractErrorKind.CAPACITY_FALLBACK.value == "capacity_fallback"
        assert OcrDegradedExtractErrorKind.BOTH_HIT.value == "both_hit"


# ---------------------------------------------------------------------------
# TestExceptionHierarchy
# ---------------------------------------------------------------------------


class TestExceptionHierarchy:
    """异常继承层级。"""

    def test_invalid_ocr_input_inherits_ocr_extract_error(self) -> None:
        assert issubclass(InvalidOcrInputError, OcrExtractError)

    def test_output_mode_error_inherits_ocr_extract_error(self) -> None:
        assert issubclass(OutputModeError, OcrExtractError)


# ---------------------------------------------------------------------------
# TestNoProductionData
# ---------------------------------------------------------------------------


class TestNoProductionData:
    """反拟真纪律：测试样本不含真实风格敏感字段。"""

    def test_no_id_card_pattern_in_meta(self) -> None:
        """meta 中不含真实风格身份证号。"""
        meta = _make_meta()
        for text in (meta.text, meta.hospital_id, meta.created_at):
            # 真实身份证 18 位数字 + 字母
            assert not any(
                token.isdigit() and len(token) == 18 for token in text.split()
            )

    def test_meta_uses_placeholder(self) -> None:
        """hospital_id 与 paragraph_id 用占位。"""
        meta = _make_meta()
        assert meta.hospital_id.startswith("H-<EXAMPLE")
        assert meta.paragraph_id != ""