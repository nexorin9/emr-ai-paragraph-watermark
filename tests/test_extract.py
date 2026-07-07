"""M4 · 双通道提取器 + 4 路径降级 测试套件。

覆盖矩阵：
    * both        → GREEN（happy path）
    * zwc_only    → YELLOW（paraphrase 通道无可用 swap）
    * paraphrase_only → YELLOW（zwc 强制失败）
    * neither     → UNKNOWN（plain text / orphan payload）
    * 双通道冲突  → zwc 优先 + conflict note
    * 不冒充通过  → neither 时 matched_* 必为 None
"""

from __future__ import annotations

import pytest

from emr_ai_watermark.embed import (
    EmbeddedParagraph,
    FallbackPath,
    ParagraphMeta,
    embed_paragraph,
)
from emr_ai_watermark.extract import (
    ExtractConfigError,
    ExtractResult,
    Verdict,
    extract_paragraph,
)
from emr_ai_watermark.paraphrase import ParaphraseDiff
from emr_ai_watermark.registry import PromptRegistry, RegistryEntry


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


_REGISTRY_PROMPT_HASHES = {
    "agent-rug-check-v1.7": "9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e",
    "agent-antibiotic-v0.9": "1a2b3c4d5e6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e8f",
    "agent-nursing-decision-v1.2": "5e6f7081928374a5b6c7d8e9f0a1b2c3d4e5f6071829a4b5c6d7e8f9a0b1c2d3",
}


@pytest.fixture
def registry() -> PromptRegistry:
    """内存构造一个 3-agent 的 PromptRegistry。"""
    entries = {
        agent_id: RegistryEntry(
            agent_id=agent_id,
            role=f"role-{agent_id}",
            department=f"dept-{agent_id}",
            prompt_version="1.0.0",
            prompt_hash=prompt_hash,
            training_cutoff_month="2026-04",
        )
        for agent_id, prompt_hash in _REGISTRY_PROMPT_HASHES.items()
    }
    return PromptRegistry(_entries=entries)


def _make_meta(
    agent_id: str = "agent-rug-check-v1.7",
    prompt_hash: str | None = None,
    paragraph_id: str = "para-001",
    created_at: str = "2026-04-12T09:18:33+08:00",
) -> ParagraphMeta:
    """构造测试用 ParagraphMeta。"""
    if prompt_hash is None:
        prompt_hash = _REGISTRY_PROMPT_HASHES[agent_id]
    text = (
        "患者入院后第3天出现低热，体温波动在37.4–37.8℃之间，"
        "咳嗽较前加重，咳少量白黏痰。目前考虑轻度社区获得性肺炎，"
        "建议完善相关检查，继续密切观察。"
    )
    return ParagraphMeta(
        paragraph_id=paragraph_id,
        text=text,
        agent_id=agent_id,
        prompt_hash=prompt_hash,
        hospital_id="H-<EXAMPLE_HOSPITAL>",
        created_at=created_at,
    )


# ---------------------------------------------------------------------------
# Happy path: both channels succeed
# ---------------------------------------------------------------------------


def test_extract_both_channels_returns_green(registry: PromptRegistry) -> None:
    """happy path：双通道均成功 → fallback_path=both, verdict=GREEN。"""
    meta = _make_meta()
    embedded = embed_paragraph(meta)
    # Sanity：embed 侧必须落到 both
    assert embedded.fallback_path == FallbackPath.BOTH

    known_diffs = {embedded.agent_id: embedded.paraphrase_diff}
    result = extract_paragraph(
        embedded.signed_text,
        registry=registry,
        known_diffs=known_diffs,
        paragraph_id=embedded.paragraph_id,
    )

    assert isinstance(result, ExtractResult)
    assert result.fallback_path == FallbackPath.BOTH
    assert result.verdict == Verdict.GREEN
    assert result.zwc_extracted is True
    assert result.paraphrase_extracted is True
    assert result.matched_agent_id == "agent-rug-check-v1.7"
    assert result.matched_prompt_hash == _REGISTRY_PROMPT_HASHES["agent-rug-check-v1.7"]
    assert result.matched_created_at == "2026-04"
    assert result.signature_valid is None  # task 9 未验签


# ---------------------------------------------------------------------------
# zwc_only path
# ---------------------------------------------------------------------------


def test_extract_zwc_only_returns_yellow(registry: PromptRegistry) -> None:
    """paraphrase 通道无可替换词 → fallback_path=zwc_only, verdict=YELLOW。"""
    meta = _make_meta()
    embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)
    assert embedded.fallback_path == FallbackPath.ZWC_ONLY

    result = extract_paragraph(
        embedded.signed_text,
        registry=registry,
        paragraph_id=embedded.paragraph_id,
    )

    assert result.fallback_path == FallbackPath.ZWC_ONLY
    assert result.verdict == Verdict.YELLOW
    assert result.zwc_extracted is True
    assert result.paraphrase_extracted is False
    assert result.matched_agent_id == "agent-rug-check-v1.7"


# ---------------------------------------------------------------------------
# paraphrase_only path
# ---------------------------------------------------------------------------


def test_extract_paraphrase_only_returns_yellow(registry: PromptRegistry) -> None:
    """zwc 强制失败 → fallback_path=paraphrase_only, verdict=YELLOW。"""
    meta = _make_meta()
    embedded = embed_paragraph(meta, _force_zwc_failure=True)
    assert embedded.fallback_path == FallbackPath.PARAPHRASE_ONLY

    # 关键：known_diffs 必须包含该 agent 的实际 diff
    known_diffs = {embedded.agent_id: embedded.paraphrase_diff}
    result = extract_paragraph(
        embedded.signed_text,
        registry=registry,
        known_diffs=known_diffs,
        paragraph_id=embedded.paragraph_id,
    )

    assert result.fallback_path == FallbackPath.PARAPHRASE_ONLY
    assert result.verdict == Verdict.YELLOW
    assert result.zwc_extracted is False
    assert result.paraphrase_extracted is True
    assert result.matched_agent_id == "agent-rug-check-v1.7"
    # matched_prompt_hash 由 registry 反查填充
    assert result.matched_prompt_hash == _REGISTRY_PROMPT_HASHES["agent-rug-check-v1.7"]


# ---------------------------------------------------------------------------
# neither path
# ---------------------------------------------------------------------------


def test_extract_plain_text_returns_neither_unknown(registry: PromptRegistry) -> None:
    """纯文本无任何水印 → neither + UNKNOWN。"""
    plain_text = (
        "这是一段没有任何水印的纯文本内容。"
        "患者的病情稳定，无明显加重，继续观察处理。"
    )
    result = extract_paragraph(
        plain_text,
        registry=registry,
        paragraph_id="plain-001",
    )

    assert result.fallback_path == FallbackPath.NEITHER
    assert result.verdict == Verdict.UNKNOWN
    assert result.zwc_extracted is False
    assert result.paraphrase_extracted is False
    # 不冒充通过：matched_* 字段必须为 None
    assert result.matched_agent_id is None
    assert result.matched_prompt_hash is None
    assert result.matched_created_at is None


def test_extract_empty_text_returns_neither_unknown(registry: PromptRegistry) -> None:
    """空文本 / 仅空白 → neither + UNKNOWN。"""
    result = extract_paragraph("", registry=registry)
    assert result.fallback_path == FallbackPath.NEITHER
    assert result.verdict == Verdict.UNKNOWN
    assert result.matched_agent_id is None


# ---------------------------------------------------------------------------
# 不冒充通过：未知 agent 不被误判为命中
# ---------------------------------------------------------------------------


def test_extract_unknown_agent_no_false_positive(registry: PromptRegistry) -> None:
    """payload 指向未在 registry 中的 agent → neither + UNKNOWN（严禁放行）。"""
    orphan_meta = ParagraphMeta(
        paragraph_id="para-orphan",
        text="某段脱敏的病程内容，包含若干中文字符用于嵌入水印。",
        agent_id="agent-unknown-v9.9",
        # 64 字符小写 hex，但不在 registry 中
        prompt_hash="ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        hospital_id="H-<EXAMPLE_HOSPITAL>",
        created_at="2026-04-12T09:18:33+08:00",
    )
    embedded = embed_paragraph(orphan_meta)
    # 嵌入成功（payload 已写入），但 registry 无法反查
    assert embedded.fallback_path in (FallbackPath.BOTH, FallbackPath.ZWC_ONLY)

    result = extract_paragraph(
        embedded.signed_text,
        registry=registry,
        paragraph_id=embedded.paragraph_id,
    )

    assert result.zwc_extracted is False  # registry 反查失败 = 不算提取成功
    assert result.fallback_path == FallbackPath.NEITHER
    assert result.verdict == Verdict.UNKNOWN
    assert result.matched_agent_id is None
    assert result.matched_prompt_hash is None


def test_extract_no_registry_no_false_positive() -> None:
    """有 payload 但未提供 registry → neither + UNKNOWN（不冒充通过）。"""
    meta = _make_meta()
    embedded = embed_paragraph(meta)
    # 即便 payload 完好，没有 registry 也不能声称匹配
    result = extract_paragraph(embedded.signed_text, registry=None)
    assert result.fallback_path == FallbackPath.NEITHER
    assert result.verdict == Verdict.UNKNOWN
    assert result.matched_agent_id is None


# ---------------------------------------------------------------------------
# known_diffs 缺失 / 异常
# ---------------------------------------------------------------------------


def test_extract_without_known_diffs_zwc_only(registry: PromptRegistry) -> None:
    """无 known_diffs 时同义通道自动跳过；零宽通道仍可命中（zwc_only）。"""
    meta = _make_meta()
    embedded = embed_paragraph(meta)
    result = extract_paragraph(
        embedded.signed_text,
        registry=registry,
        known_diffs=None,
        paragraph_id=embedded.paragraph_id,
    )
    assert result.fallback_path == FallbackPath.ZWC_ONLY
    assert result.paraphrase_extracted is False
    assert result.matched_agent_id == "agent-rug-check-v1.7"


def test_extract_with_empty_known_diffs_zwc_only(registry: PromptRegistry) -> None:
    """known_diffs 空 dict 等价于 None。"""
    meta = _make_meta()
    embedded = embed_paragraph(meta)
    result = extract_paragraph(
        embedded.signed_text,
        registry=registry,
        known_diffs={},
        paragraph_id=embedded.paragraph_id,
    )
    assert result.fallback_path == FallbackPath.ZWC_ONLY


def test_extract_invalid_known_diffs_type_raises() -> None:
    """known_diffs 类型异常 → 抛 ExtractConfigError。"""
    with pytest.raises(ExtractConfigError):
        extract_paragraph("某文本", known_diffs=["not", "a", "dict"])  # type: ignore[arg-type]


def test_extract_invalid_output_mode_raises() -> None:
    """output_mode 非法值 → 抛 ExtractConfigError。"""
    with pytest.raises(ExtractConfigError):
        extract_paragraph("某文本", output_mode="chatty")  # type: ignore[arg-type]


def test_extract_invalid_query_text_type_raises() -> None:
    """query_text 非 str → 抛 ExtractConfigError。"""
    with pytest.raises(ExtractConfigError):
        extract_paragraph(b"bytes not allowed")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 双通道冲突：zwc 与 paraphrase 命中不同 agent
# ---------------------------------------------------------------------------


def test_extract_dual_channel_conflict_keeps_zwc(registry: PromptRegistry) -> None:
    """zwc 命中 agent-A，paraphrase 命中 agent-B → 保留 zwc + 记录冲突。"""
    meta = _make_meta()
    embedded = embed_paragraph(meta)
    # 实际 paraphrase swaps 中 after 词之一 ("收住") 出现在文本中；
    # 故意把这个 after 词归到「另一个 agent」的 diff，模拟 agent-B 误命中。
    conflicting_diff = ParaphraseDiff(
        before=("入院",),
        after=("收住",),  # 真实 swap 后的词，文本中确实存在
        positions=((2, 4),),
        engine="rule",
        model_id="",
    )
    known_diffs = {"agent-other-v0.0": conflicting_diff}
    result = extract_paragraph(
        embedded.signed_text,
        registry=registry,
        known_diffs=known_diffs,
        paragraph_id=embedded.paragraph_id,
    )
    # ZWC 优先：matched_agent_id 应为 zwc 命中值
    assert result.matched_agent_id == "agent-rug-check-v1.7"
    # 双通道都 extract=True → fallback_path = both
    assert result.fallback_path == FallbackPath.BOTH
    assert result.zwc_extracted is True
    assert result.paraphrase_extracted is True
    # 冲突应在 notes 中记录
    assert any("conflict" in n for n in result.notes)


# ---------------------------------------------------------------------------
# Verdict / fallback_path 一致性矩阵
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "force_zwc_failure,force_paraphrase_no_swap,expected_path,expected_verdict",
    [
        (False, False, FallbackPath.BOTH, Verdict.GREEN),
        (False, True, FallbackPath.ZWC_ONLY, Verdict.YELLOW),
        (True, False, FallbackPath.PARAPHRASE_ONLY, Verdict.YELLOW),
    ],
)
def test_extract_verdict_path_consistency_matrix(
    registry: PromptRegistry,
    force_zwc_failure: bool,
    force_paraphrase_no_swap: bool,
    expected_path: FallbackPath,
    expected_verdict: Verdict,
) -> None:
    """参数化：4 路径中 3 个可达路径的 verdict 一致性。"""
    meta = _make_meta()
    embedded = embed_paragraph(
        meta,
        _force_zwc_failure=force_zwc_failure,
        _force_paraphrase_no_swap=force_paraphrase_no_swap,
    )
    assert embedded.fallback_path == expected_path
    known_diffs = {embedded.agent_id: embedded.paraphrase_diff}
    result = extract_paragraph(
        embedded.signed_text,
        registry=registry,
        known_diffs=known_diffs,
        paragraph_id=embedded.paragraph_id,
    )
    assert result.fallback_path == expected_path
    assert result.verdict == expected_verdict


# ---------------------------------------------------------------------------
# to_dict 序列化
# ---------------------------------------------------------------------------


def test_extract_result_to_dict_keys() -> None:
    """ExtractResult.to_dict 输出包含 spec.md §4.4 全部字段。"""
    result = ExtractResult(
        paragraph_id="p1",
        verdict=Verdict.GREEN,
        matched_agent_id="agent-x",
        matched_prompt_hash="9" * 64,
        matched_created_at="2026-04",
        signature_valid=True,
        zwc_extracted=True,
        paraphrase_extracted=True,
        fallback_path=FallbackPath.BOTH,
        notes=["ok"],
    )
    d = result.to_dict()
    assert d["paragraph_id"] == "p1"
    assert d["verdict"] == "GREEN"
    assert d["fallback_path"] == "both"
    assert d["matched_agent_id"] == "agent-x"
    assert d["matched_prompt_hash"] == "9" * 64
    assert d["matched_created_at"] == "2026-04"
    assert d["signature_valid"] is True
    assert d["zwc_extracted"] is True
    assert d["paraphrase_extracted"] is True
    assert d["notes"] == "ok"


# ---------------------------------------------------------------------------
# Month 反解边界
# ---------------------------------------------------------------------------


def test_extract_month_decode_various_months(registry: PromptRegistry) -> None:
    """created_at 不同月份均能正确反解。"""
    for month, expected in [
        ("2026-01-15T08:00:00+08:00", "2026-01"),
        ("2026-06-30T23:59:59+08:00", "2026-06"),
        ("2026-12-01T00:00:00+08:00", "2026-12"),
    ]:
        meta = _make_meta(created_at=month, paragraph_id=f"para-{month[:7]}")
        embedded = embed_paragraph(meta)
        result = extract_paragraph(
            embedded.signed_text,
            registry=registry,
            paragraph_id=embedded.paragraph_id,
        )
        assert result.matched_created_at == expected


def test_extract_month_decode_placeholder_returns_none(registry: PromptRegistry) -> None:
    """created_at 为占位符（如 <EXAMPLE_DAY>-01）时 matched_created_at 为 None。"""
    meta = _make_meta(created_at="<EXAMPLE_DAY>-01", paragraph_id="para-placeholder")
    embedded = embed_paragraph(meta)
    result = extract_paragraph(
        embedded.signed_text,
        registry=registry,
        paragraph_id=embedded.paragraph_id,
    )
    assert result.matched_agent_id == "agent-rug-check-v1.7"
    assert result.matched_created_at is None  # 0x0000 占位编码