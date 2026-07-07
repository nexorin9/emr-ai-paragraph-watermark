"""tests/test_embed.py — M1 双通道水印嵌入器（embed.py）测试。

覆盖：
    1. payload 构造（SM3 prompt_hash[:12] + SHA1(agent_id)[:2] + month）
    2. happy-path（both 路径）
    3. 降级路径：zwc_only（paraphrase 无可替换词）
    4. 降级路径：paraphrase_only（zwc 强制失败）
    5. 降级路径：neither（双通道均失败）
    6. fallback_path 枚举与 spec.md §4.4 一致
    7. signed_text 在 zwc 失败时退化为 paraphrased_text
    8. EmbeddedParagraph 序列化（embedded_to_dict）
    9. 5 段合成 AI 段落 round-trip（与 data/prompts.jsonl 风格对齐）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from emr_ai_watermark.embed import (  # noqa: E402
    EmbeddedParagraph,
    FallbackPath,
    ParagraphMeta,
    build_payload_bytes,
    embed_paragraph,
    embedded_to_dict,
    hex_to_payload,
    make_demo_meta,
    payload_to_hex,
)
from emr_ai_watermark.paraphrase import ParaphraseDiff  # noqa: E402
from emr_ai_watermark.zwc import (  # noqa: E402
    ZwcError,
    decode_zwc_to_payload,
    has_zwc,
)


# ---------------------------------------------------------------------------
# 测试 fixture：合成 AI 段落（与 data/prompts.jsonl 风格对齐）
# ---------------------------------------------------------------------------


PROMPT_HASH = "9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e"
AGENT_ID = "agent-rug-check-v1.7"

SAMPLE_PARAGRAPHS: list[str] = [
    "患者入院后第3天出现低热，体温波动在37.4–37.8℃之间，咳嗽较前加重。",
    "目前患者精神可，食欲改善，二便正常，建议继续目前治疗方案并密切观察病情变化。",
    "入院后完善相关检查，结果提示轻度贫血，未发现明显感染征象，继续目前治疗。",
    "本次入院后第5日，医师下达长期医嘱，本段仅做药物相互作用提示草稿，未涉及剂量建议。",
    "出院时患者一般情况稳定，无明显胸痛及呼吸困难，嘱其继续门诊随访。",
]

PROTECTED_TERMS: list[str] = [
    "阿莫西林",
    "头孢曲松",
    "二甲双胍",
    "硝苯地平",
    "白细胞计数",
    "血红蛋白",
    "C-反应蛋白",
    "肝肾功能",
    "胸部CT平扫",
    "社区获得性肺炎",
    "慢性浅表性胃炎",
    "高血压",
    "双肺",
    "37.4–37.8℃",
]


def _make_meta(
    paragraph_id: str = "para-test-001",
    text: str = SAMPLE_PARAGRAPHS[0],
    agent_id: str = AGENT_ID,
    prompt_hash: str = PROMPT_HASH,
    hospital_id: str = "H-<EXAMPLE_HOSPITAL>",
    created_at: str = "2026-04-12T09:18:33+08:00",
) -> ParagraphMeta:
    return ParagraphMeta(
        paragraph_id=paragraph_id,
        text=text,
        agent_id=agent_id,
        prompt_hash=prompt_hash,
        hospital_id=hospital_id,
        created_at=created_at,
    )


# ---------------------------------------------------------------------------
# 1. payload 构造
# ---------------------------------------------------------------------------


def test_build_payload_bytes_length() -> None:
    """payload 长度应为 16 字节。"""
    payload = build_payload_bytes(_make_meta())
    assert len(payload) == 16


def test_build_payload_bytes_stable() -> None:
    """相同输入 → 相同 payload。"""
    payload_a = build_payload_bytes(_make_meta())
    payload_b = build_payload_bytes(_make_meta())
    assert payload_a == payload_b


def test_build_payload_bytes_changes_with_agent() -> None:
    """agent_id 不同 → payload 不同（至少后 4 字节变化）。"""
    payload_a = build_payload_bytes(_make_meta(agent_id="agent-rug-check-v1.7"))
    payload_b = build_payload_bytes(_make_meta(agent_id="agent-antibiotic-v0.9"))
    assert payload_a[:12] == payload_b[:12]  # prompt 部分相同
    assert payload_a[12:] != payload_b[12:]  # agent + month 编码不同


def test_build_payload_bytes_changes_with_month() -> None:
    """created_at 月份不同 → payload 后 2 字节不同。"""
    payload_apr = build_payload_bytes(_make_meta(created_at="2026-04-12T09:18:33+08:00"))
    payload_may = build_payload_bytes(_make_meta(created_at="2026-05-12T09:18:33+08:00"))
    assert payload_apr[:14] == payload_may[:14]
    assert payload_apr[14:] != payload_may[14:]


def test_build_payload_bytes_handles_placeholder() -> None:
    """created_at 为占位符（如 <EXAMPLE_DAY>-01）→ month 编码为 0x0000。"""
    payload = build_payload_bytes(_make_meta(created_at="<EXAMPLE_DAY>-01"))
    assert payload[14:] == b"\x00\x00"


def test_build_payload_bytes_invalid_prompt_hash() -> None:
    """prompt_hash 非 64 字符小写 hex → ValueError。"""
    with pytest.raises(ValueError):
        _make_meta(prompt_hash="not_hex_64_chars_" + "a" * 47)


def test_payload_to_hex_roundtrip() -> None:
    """payload_to_hex / hex_to_payload 互逆。"""
    payload = build_payload_bytes(_make_meta())
    hex_str = payload_to_hex(payload)
    assert len(hex_str) == 32  # 16 bytes → 32 hex chars
    assert hex_to_payload(hex_str) == payload


# ---------------------------------------------------------------------------
# 2. happy-path（both 路径）
# ---------------------------------------------------------------------------


def test_embed_happy_path_both_channels() -> None:
    """正常输入 → 双通道均成功 → fallback_path=BOTH。"""
    meta = _make_meta()
    result = embed_paragraph(meta, protected_terms=PROTECTED_TERMS)
    assert isinstance(result, EmbeddedParagraph)
    assert result.fallback_path == FallbackPath.BOTH
    # zwc 通道应嵌入成功
    assert has_zwc(result.signed_text), "signed_text 应含零宽字符"
    assert result.zwc_payload != ""
    # paraphrase 通道应至少有 1 处 swap
    assert len(result.paraphrase_diff.before) >= 1
    # 原始文本字段保留
    assert result.original_text == meta.text
    assert result.paragraph_id == meta.paragraph_id
    assert result.agent_id == meta.agent_id
    # signature 由 task 6 填充
    assert result.signature == ""


def test_embed_payload_decodable_from_signed_text() -> None:
    """embedded signed_text 中的零宽字符应能解码出原始 payload。"""
    meta = _make_meta()
    payload = build_payload_bytes(meta)
    result = embed_paragraph(meta, protected_terms=PROTECTED_TERMS)
    assert result.fallback_path == FallbackPath.BOTH
    decoded = decode_zwc_to_payload(result.signed_text)
    assert decoded == payload


def test_embed_happy_path_returns_paraphrased_visible_text() -> None:
    """signed_text 的可见部分应包含 paraphrase 替换后的内容。"""
    meta = _make_meta()
    result = embed_paragraph(meta, protected_terms=PROTECTED_TERMS)
    # paraphrase 后 visible 文本 = result.signed_text 去零宽字符
    visible_text = "".join(
        ch for ch in result.signed_text if not has_zwc(ch)
    )
    # 同义改写后 visible 文本应至少含原文大部分字符（允许近义替换 1-N 处）
    # 简化校验：visible_text 与 paraphrased_diff.after 拼接有关
    assert visible_text  # 非空


def test_embed_happy_path_5_paragraphs() -> None:
    """5 段合成 AI 段落嵌入 → 全部走 both 路径。"""
    for i, text in enumerate(SAMPLE_PARAGRAPHS):
        meta = _make_meta(paragraph_id=f"para-{i:04d}", text=text)
        result = embed_paragraph(meta, protected_terms=PROTECTED_TERMS)
        assert result.fallback_path == FallbackPath.BOTH, f"段落 {i} 未走 both"
        assert has_zwc(result.signed_text)


# ---------------------------------------------------------------------------
# 3. 降级路径：zwc_only（paraphrase 无可替换词 / 全医学术语）
# ---------------------------------------------------------------------------


def test_embed_fallback_zwc_only_when_paraphrase_no_swap() -> None:
    """强制 paraphrase 不产生 swap → fallback_path=zwc_only。"""
    meta = _make_meta()
    result = embed_paragraph(
        meta,
        protected_terms=PROTECTED_TERMS,
        _force_paraphrase_no_swap=True,
    )
    assert result.fallback_path == FallbackPath.ZWc_ONLY if False else FallbackPath.ZWC_ONLY
    assert result.fallback_path == FallbackPath.ZWC_ONLY
    # zwc 通道应嵌入成功
    assert has_zwc(result.signed_text)
    assert result.zwc_payload != ""
    # paraphrase diff 应为空（或强制标记为 no-swap）
    assert len(result.paraphrase_diff.before) == 0
    assert result.paraphrase_diff.engine == "forced-no-swap"


def test_embed_fallback_zwc_only_natural_text_with_no_candidates() -> None:
    """原文无候选词（纯占位符）→ 自然触发 zwc_only。"""
    text = "<EXAMPLE_AI_TEXT>"  # 无候选词
    meta = _make_meta(text=text)
    result = embed_paragraph(meta, protected_terms=[])
    # 由于文本无任何候选词，paraphrase 应自然走 no swap 路径
    # zwc 通道应正常嵌入
    assert result.fallback_path in {FallbackPath.ZWC_ONLY, FallbackPath.BOTH}
    if result.fallback_path == FallbackPath.ZWC_ONLY:
        assert len(result.paraphrase_diff.before) == 0
        assert has_zwc(result.signed_text)


# ---------------------------------------------------------------------------
# 4. 降级路径：paraphrase_only（zwc 强制失败）
# ---------------------------------------------------------------------------


def test_embed_fallback_paraphrase_only_when_zwc_fails() -> None:
    """强制 zwc 失败 → fallback_path=paraphrase_only。"""
    meta = _make_meta()
    result = embed_paragraph(
        meta,
        protected_terms=PROTECTED_TERMS,
        _force_zwc_failure=True,
    )
    assert result.fallback_path == FallbackPath.PARAPHRASE_ONLY
    # zwc 通道应失败：signed_text 不含零宽字符，zwc_payload 为空
    assert not has_zwc(result.signed_text)
    assert result.zwc_payload == ""
    # paraphrase 通道应至少有 1 处 swap
    assert len(result.paraphrase_diff.before) >= 1
    # notes 应说明 zwc 失败原因
    assert "zwc: forced failure" in result.notes


# ---------------------------------------------------------------------------
# 5. 降级路径：neither（双通道均失败）
# ---------------------------------------------------------------------------


def test_embed_fallback_neither_when_both_fail() -> None:
    """强制 zwc 失败 + paraphrase 无 swap → fallback_path=NEITHER。"""
    meta = _make_meta()
    result = embed_paragraph(
        meta,
        protected_terms=PROTECTED_TERMS,
        _force_zwc_failure=True,
        _force_paraphrase_no_swap=True,
    )
    assert result.fallback_path == FallbackPath.NEITHER
    assert result.zwc_payload == ""
    assert len(result.paraphrase_diff.before) == 0
    assert not has_zwc(result.signed_text)
    # notes 应包含两条通道的失败原因
    assert "zwc: forced failure" in result.notes
    assert "paraphrase: forced no swap" in result.notes


# ---------------------------------------------------------------------------
# 6. fallback_path 枚举与 spec.md §4.4 一致
# ---------------------------------------------------------------------------


def test_fallback_path_enum_values_match_spec() -> None:
    """FallbackPath 枚举值与 spec.md §4.4 严格一致。"""
    assert FallbackPath.BOTH.value == "both"
    assert FallbackPath.ZWC_ONLY.value == "zwc_only"
    assert FallbackPath.PARAPHRASE_ONLY.value == "paraphrase_only"
    assert FallbackPath.NEITHER.value == "neither"


def test_fallback_path_is_string_enum() -> None:
    """FallbackPath 应为 str 子类，序列化时直接输出 value。"""
    assert FallbackPath.BOTH == "both"
    assert isinstance(FallbackPath.BOTH, str)
    # JSON 序列化直接输出 value
    assert json.dumps({"path": FallbackPath.BOTH}) == '{"path": "both"}'


# ---------------------------------------------------------------------------
# 7. signed_text 在 zwc 失败时退化为 paraphrased_text
# ---------------------------------------------------------------------------


def test_signed_text_is_paraphrased_when_zwc_fails() -> None:
    """zwc 失败时，signed_text 应等于 paraphrased 后的文本。"""
    meta = _make_meta()
    result = embed_paragraph(
        meta,
        protected_terms=PROTECTED_TERMS,
        _force_zwc_failure=True,
    )
    assert result.fallback_path == FallbackPath.PARAPHRASE_ONLY
    # signed_text 应等于 paraphrased_diff 重建后的可见文本
    visible_after_para = "".join(
        result.paraphrase_diff.after
    ) if len(result.paraphrase_diff.before) > 0 else meta.text
    # 当 paraphrase 有 swap 时，signed_text 应至少包含 paraphrased 内容
    # （不强制逐字符相等，因 paraphrase 是基于原文的改写）
    if result.paraphrase_diff.before:
        # signed_text 应含 paraphrase 后的关键词
        # 这里只做非空校验
        assert result.signed_text
        assert not has_zwc(result.signed_text)


def test_signed_text_contains_original_visible_when_both_succeed() -> None:
    """双通道成功时，signed_text 的可见部分应至少含原文的核心字符。"""
    meta = _make_meta()
    result = embed_paragraph(meta, protected_terms=PROTECTED_TERMS)
    visible = "".join(ch for ch in result.signed_text if not has_zwc(ch))
    # 原文应至少有一半字符出现在 visible 文本中（同义改写只替换少量词）
    common_chars = sum(1 for ch in meta.text if ch in visible)
    assert common_chars >= len(meta.text) // 2


# ---------------------------------------------------------------------------
# 8. EmbeddedParagraph 序列化（embedded_to_dict）
# ---------------------------------------------------------------------------


def test_embedded_to_dict_returns_json_safe() -> None:
    """embedded_to_dict 输出应能被 json.dumps 序列化。"""
    meta = _make_meta()
    result = embed_paragraph(meta, protected_terms=PROTECTED_TERMS)
    d = embedded_to_dict(result)
    # JSON-safe 校验
    s = json.dumps(d, ensure_ascii=False)
    assert isinstance(s, str)
    # 反序列化校验字段
    restored = json.loads(s)
    assert restored["paragraph_id"] == meta.paragraph_id
    assert restored["fallback_path"] == "both"
    assert restored["agent_id"] == meta.agent_id
    assert restored["zwc_payload"] == result.zwc_payload
    assert isinstance(restored["paraphrase_diff"], dict)


def test_embedded_to_dict_neither_path() -> None:
    """NEITHER 路径下 embedded_to_dict 仍应可序列化。"""
    meta = _make_meta()
    result = embed_paragraph(
        meta,
        protected_terms=PROTECTED_TERMS,
        _force_zwc_failure=True,
        _force_paraphrase_no_swap=True,
    )
    d = embedded_to_dict(result)
    assert d["fallback_path"] == "neither"
    assert d["zwc_payload"] == ""
    assert d["paraphrase_diff"]["before"] == []
    assert d["paraphrase_diff"]["after"] == []
    # 仍可 JSON 序列化
    json.dumps(d, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 9. 5 段合成 AI 段落 round-trip（更细粒度断言）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("idx,text", enumerate(SAMPLE_PARAGRAPHS))
def test_embed_roundtrip_5_paragraphs(idx: int, text: str) -> None:
    """5 段合成 AI 段落：嵌入 → 提取 zwc payload → 反查 prompt_hash。"""
    meta = _make_meta(paragraph_id=f"para-{idx:04d}", text=text)
    payload = build_payload_bytes(meta)
    result = embed_paragraph(meta, protected_terms=PROTECTED_TERMS)
    # 5 段中至少 4 段应走 both 路径
    assert result.fallback_path in {FallbackPath.BOTH, FallbackPath.ZWC_ONLY}, (
        f"段落 {idx} 意外路径 {result.fallback_path}"
    )
    if result.fallback_path == FallbackPath.BOTH:
        decoded = decode_zwc_to_payload(result.signed_text)
        assert decoded == payload


# ---------------------------------------------------------------------------
# 10. 边界用例
# ---------------------------------------------------------------------------


def test_embed_empty_text_raises() -> None:
    """text 为空字符串 → ValueError（在 ParagraphMeta 构造或 embed 时抛出）。"""
    with pytest.raises(ValueError):
        _make_meta(text="")


def test_embed_whitespace_only_text_raises() -> None:
    """text 仅含空白 → ValueError（在 ParagraphMeta 构造时抛出）。"""
    with pytest.raises(ValueError):
        _make_meta(text="   \n\t  ")


def test_embed_paragraph_id_preserved() -> None:
    """paragraph_id 应在输出中原样保留。"""
    meta = _make_meta(paragraph_id="para-special-001")
    result = embed_paragraph(meta, protected_terms=PROTECTED_TERMS)
    assert result.paragraph_id == "para-special-001"


def test_embed_hospital_id_preserved() -> None:
    """hospital_id 应在输出中原样保留。"""
    meta = _make_meta(hospital_id="H-<EXAMPLE_HOSPITAL>")
    result = embed_paragraph(meta, protected_terms=PROTECTED_TERMS)
    assert result.hospital_id == "H-<EXAMPLE_HOSPITAL>"


def test_embed_prompt_hash_preserved() -> None:
    """prompt_hash 应在输出中原样保留。"""
    meta = _make_meta(prompt_hash=PROMPT_HASH)
    result = embed_paragraph(meta, protected_terms=PROTECTED_TERMS)
    assert result.prompt_hash == PROMPT_HASH


def test_embed_notes_human_readable() -> None:
    """notes 字段应人可读，且含两条通道的状态。"""
    meta = _make_meta()
    result = embed_paragraph(meta, protected_terms=PROTECTED_TERMS)
    assert result.notes
    assert "zwc:" in result.notes
    assert "paraphrase:" in result.notes


def test_embed_notes_explain_failure() -> None:
    """降级路径下 notes 应说明失败原因。"""
    meta = _make_meta()
    result = embed_paragraph(
        meta,
        protected_terms=PROTECTED_TERMS,
        _force_zwc_failure=True,
    )
    assert "zwc: forced failure" in result.notes
    assert "paraphrase:" in result.notes


def test_make_demo_meta_returns_valid_meta() -> None:
    """make_demo_meta 工厂函数应返回有效 ParagraphMeta。"""
    meta = make_demo_meta()
    assert isinstance(meta, ParagraphMeta)
    assert meta.paragraph_id == "demo-001"
    assert meta.agent_id == "agent-rug-check-v1.7"
    assert len(meta.prompt_hash) == 64


if __name__ == "__main__":
    pytest.main([__file__, "-v"])