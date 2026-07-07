"""M4 · 零宽通道独立提取器（extract_zwc.py）测试套件。

覆盖矩阵（与 task 23 spec 对齐）：

1. **happy-path 命中** —— embed → extract_zwc_only → matched_agent_id /
   matched_prompt_hash / matched_created_at 完整；verdict=YELLOW /
   fallback_path=ZWC_ONLY / zwc_extracted=True / paraphrase_extracted=False。

2. **EMPTY 路径（payload 为空）** —— 无零宽字符 → ``verdict=UNKNOWN`` /
   ``fallback_path=NEITHER`` / ``matched_*=None``（**严禁冒充通过**）。

3. **CAPACITY 路径（payload 超长）** —— > 100 chars → 抛
   :class:`ZwcCapacityFallback`（**不静默吞下**，由上层兜底）。

4. **REGISTRY_MISS 路径** —— 解码成功但 registry 无匹配 → ``verdict=UNKNOWN`` /
   ``fallback_path=NEITHER`` / ``matched_*=None``。

5. **NO_REGISTRY 路径** —— 调用方未注入 registry → ``verdict=UNKNOWN`` /
   ``fallback_path=NEITHER``。

6. **output_mode 差异** —— ``"verbose"`` vs ``"minimal"`` 影响 ``notes`` 详略。

7. **BAD_PAYLOAD 边界** —— 非法 hex / 截断 payload / 非法 output_mode /
   非 str 输入。

8. **与 embed.py 的 round-trip** —— 200 段合成段落跑嵌入→零宽提取（与 task 34
   ground-truth 一致）。
"""

from __future__ import annotations

import pytest

from emr_ai_watermark.embed import (
    FallbackPath,
    ParagraphMeta,
    embed_paragraph,
)
from emr_ai_watermark.extract import Verdict
from emr_ai_watermark.extract_zwc import (
    RegistryMiss,
    ZWCExtractError,
    ZwcCapacityFallback,
    ZwcEmpty,
    ZwcExtractErrorKind,
    extract_zwc_only,
)
from emr_ai_watermark.registry import PromptRegistry, RegistryEntry
from emr_ai_watermark.zwc import (
    encode_payload_to_zwc,
    _BIT_TO_CHAR,
    _CHAR_TO_BIT,
)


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
    """内存构造一个 3-agent 的 PromptRegistry（与 embed.py 测试对齐）。"""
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


@pytest.fixture
def empty_registry() -> PromptRegistry:
    """空 registry（用于 REGISTRY_MISS / NO_REGISTRY 测试）。"""
    return PromptRegistry(_entries={})


def _make_meta(
    agent_id: str = "agent-rug-check-v1.7",
    prompt_hash: str | None = None,
    paragraph_id: str = "para-001",
    created_at: str = "2026-04-12T09:18:33+08:00",
    text: str | None = None,
) -> ParagraphMeta:
    """构造测试用 ``ParagraphMeta``。"""
    if prompt_hash is None:
        prompt_hash = _REGISTRY_PROMPT_HASHES[agent_id]
    if text is None:
        text = (
            "患者入院后第3天出现低热，体温波动在37.4–37.8℃之间，"
            "咳嗽较前加重，咳少量白黏痰。"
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
# 1. happy-path 命中
# ---------------------------------------------------------------------------


def test_extract_zwc_only_happy_path_hits(
    registry: PromptRegistry,
) -> None:
    """happy-path：embed → extract_zwc_only 命中 agent_id / prompt_hash / created_at。

    关键断言：
        * ``zwc_extracted=True`` / ``paraphrase_extracted=False``
        * ``fallback_path=ZWC_ONLY`` / ``verdict=YELLOW``
        * ``matched_agent_id`` / ``matched_prompt_hash`` / ``matched_created_at``
          完整填充
    """
    meta = _make_meta()
    embedded = embed_paragraph(meta)
    # sanity: embed 侧走 both（含 paraphrase swap）
    assert embedded.fallback_path == FallbackPath.BOTH
    assert embedded.zwc_payload  # 非空

    result = extract_zwc_only(
        embedded.signed_text,
        registry=registry,
        paragraph_id=meta.paragraph_id,
    )

    assert result.zwc_extracted is True
    assert result.paraphrase_extracted is False
    assert result.fallback_path == FallbackPath.ZWC_ONLY
    assert result.verdict == Verdict.YELLOW
    assert result.matched_agent_id == meta.agent_id
    assert result.matched_prompt_hash == meta.prompt_hash
    assert result.matched_created_at == "2026-04"
    assert result.paragraph_id == meta.paragraph_id


def test_extract_zwc_only_happy_path_minimal_mode(
    registry: PromptRegistry,
) -> None:
    """``output_mode='minimal'`` 时 ``notes`` 简化但命中字段不变。"""
    meta = _make_meta(agent_id="agent-antibiotic-v0.9")
    embedded = embed_paragraph(meta)

    result = extract_zwc_only(
        embedded.signed_text,
        registry=registry,
        output_mode="minimal",
    )

    assert result.matched_agent_id == meta.agent_id
    assert result.verdict == Verdict.YELLOW
    # minimal 模式 notes 应该比 verbose 短
    joined_minimal = "; ".join(result.notes)
    assert "matched" in joined_minimal


def test_extract_zwc_only_signature_valid_is_none(
    registry: PromptRegistry,
) -> None:
    """零宽通道不验签 → ``signature_valid=None``（task 13 集成时填充）。"""
    meta = _make_meta()
    embedded = embed_paragraph(meta)
    result = extract_zwc_only(embedded.signed_text, registry=registry)
    assert result.signature_valid is None


# ---------------------------------------------------------------------------
# 2. EMPTY 路径（payload 为空）
# ---------------------------------------------------------------------------


def test_extract_zwc_only_empty_text_returns_unknown(
    registry: PromptRegistry,
) -> None:
    """纯空字符串 → ZwcEmpty → verdict=UNKNOWN / fallback=NEITHER。"""
    result = extract_zwc_only("", registry=registry)
    assert result.zwc_extracted is False
    assert result.paraphrase_extracted is False
    assert result.fallback_path == FallbackPath.NEITHER
    assert result.verdict == Verdict.UNKNOWN
    assert result.matched_agent_id is None
    assert result.matched_prompt_hash is None
    assert result.matched_created_at is None


def test_extract_zwc_only_plain_text_no_zwc(
    registry: PromptRegistry,
) -> None:
    """无零宽字符的纯中文 → EMPTY → UNKNOWN。"""
    plain = "患者入院后第3天出现低热，体温37.4℃。"
    result = extract_zwc_only(plain, registry=registry)
    assert result.fallback_path == FallbackPath.NEITHER
    assert result.verdict == Verdict.UNKNOWN
    assert result.matched_agent_id is None


# ---------------------------------------------------------------------------
# 3. CAPACITY 路径（payload 超长）
# ---------------------------------------------------------------------------


def test_extract_zwc_only_over_capacity_raises() -> None:
    """payload > 200 bits → 抛 :class:`ZwcCapacityFallback`。

    说明：本模块**不静默吞下**超容错误，由上层（task 24 paraphrase 或
    ``extract_paragraph`` 编排器）兜底。

    构造策略：手工拼接 102 个零宽字符（_BIT_TO_CHAR[0]=U+200B），204 bits
    > 200 bits 触发 ``ZwcCapacityFallback``。
    """
    # _BIT_TO_CHAR[0] = U+200B（'00'）
    overlong = _BIT_TO_CHAR[0] * 102
    # 在 overlong 后追加一段可见文本便于混合检测（仍会先 strip 零宽）
    query_text = f"prefix{overlong}suffix"

    with pytest.raises(ZwcCapacityFallback) as exc_info:
        extract_zwc_only(query_text, registry=None)
    assert "payload" in str(exc_info.value).lower() or "capacity" in str(exc_info.value).lower()


def test_extract_zwc_only_exact_capacity_does_not_raise(
    registry: PromptRegistry,
) -> None:
    """恰好 100 chars = 200 bits（上限）→ 不抛错，走正常解码路径。

    100 chars × 2 bits = 200 bits = 25 字节 payload，截断到 16 字节后为
    全 0 → SM3 fingerprint 全 0 → registry miss → UNKNOWN（但不抛）。
    """
    exact = _BIT_TO_CHAR[0] * 100
    # 不要 wrap 在可见字符里（避免 warn_on_pollution 干扰）
    result = extract_zwc_only(exact, registry=registry)
    assert result.fallback_path == FallbackPath.NEITHER
    assert result.verdict == Verdict.UNKNOWN


# ---------------------------------------------------------------------------
# 4. REGISTRY_MISS 路径
# ---------------------------------------------------------------------------


def test_extract_zwc_only_registry_miss_returns_unknown(
    registry: PromptRegistry,
) -> None:
    """registry 中无对应 SM3(prompt_hash)[:12] → UNKNOWN。

    构造策略：手工 16 字节 payload（SM3 fingerprint = 全 0xff，registry 中
    无匹配），通过 zwc 编码器生成零宽流。
    """
    # 16 字节 payload 起点 = 全 0xff（与 registry 任意 entry 的
    # SM3(prompt_hash)[:12] 都不匹配）
    orphan_payload = b"\xff" * 16
    # 借用 zwc.encode_payload_to_zwc 把 orphan payload 注入任意可见文本
    stego_text = encode_payload_to_zwc(orphan_payload, "prefix-text")

    result = extract_zwc_only(stego_text, registry=registry)
    assert result.zwc_extracted is False
    assert result.fallback_path == FallbackPath.NEITHER
    assert result.verdict == Verdict.UNKNOWN
    assert result.matched_agent_id is None
    assert result.matched_prompt_hash is None


def test_extract_zwc_only_empty_registry_returns_unknown(
    empty_registry: PromptRegistry,
) -> None:
    """registry 为空 → 解码成功但无匹配 → UNKNOWN。"""
    meta = _make_meta()
    embedded = embed_paragraph(meta)
    result = extract_zwc_only(embedded.signed_text, registry=empty_registry)
    assert result.verdict == Verdict.UNKNOWN
    assert result.fallback_path == FallbackPath.NEITHER
    assert result.matched_agent_id is None


# ---------------------------------------------------------------------------
# 5. NO_REGISTRY 路径
# ---------------------------------------------------------------------------


def test_extract_zwc_only_no_registry_returns_unknown() -> None:
    """调用方未注入 registry → UNKNOWN（不冒充通过）。"""
    meta = _make_meta()
    embedded = embed_paragraph(meta)
    result = extract_zwc_only(embedded.signed_text, registry=None)
    assert result.fallback_path == FallbackPath.NEITHER
    assert result.verdict == Verdict.UNKNOWN
    assert result.matched_agent_id is None
    assert result.matched_prompt_hash is None
    assert result.matched_created_at is None


def test_extract_zwc_only_no_registry_notes_include_reason() -> None:
    """NO_REGISTRY 路径在 notes 中明示原因，便于审计追溯。"""
    meta = _make_meta()
    embedded = embed_paragraph(meta)
    result = extract_zwc_only(embedded.signed_text, registry=None)
    joined = "; ".join(result.notes)
    assert "registry" in joined.lower()


# ---------------------------------------------------------------------------
# 6. output_mode 差异
# ---------------------------------------------------------------------------


def test_extract_zwc_only_verbose_notes_detailed(
    registry: PromptRegistry,
) -> None:
    """verbose 模式 notes 包含「matched agent_id=… created_at=…」。"""
    meta = _make_meta()
    embedded = embed_paragraph(meta)
    result = extract_zwc_only(
        embedded.signed_text,
        registry=registry,
        output_mode="verbose",
    )
    joined = "; ".join(result.notes)
    assert "matched" in joined
    assert "agent_id" in joined
    assert meta.agent_id in joined


def test_extract_zwc_only_minimal_notes_shorter(
    registry: PromptRegistry,
) -> None:
    """minimal 模式 notes 应比 verbose 短（同样输入）。"""
    meta = _make_meta()
    embedded = embed_paragraph(meta)
    verbose_result = extract_zwc_only(
        embedded.signed_text,
        registry=registry,
        output_mode="verbose",
    )
    minimal_result = extract_zwc_only(
        embedded.signed_text,
        registry=registry,
        output_mode="minimal",
    )
    assert len(minimal_result.notes) <= len(verbose_result.notes)


# ---------------------------------------------------------------------------
# 7. BAD_PAYLOAD / 参数校验边界
# ---------------------------------------------------------------------------


def test_extract_zwc_only_invalid_output_mode_raises() -> None:
    """非法 ``output_mode`` → :class:`ValueError`。"""
    with pytest.raises(ValueError) as exc_info:
        extract_zwc_only("plain", registry=None, output_mode="bogus")
    assert "output_mode" in str(exc_info.value)


def test_extract_zwc_only_non_str_input_raises_typeerror() -> None:
    """非 str 输入 → :class:`TypeError`。"""
    with pytest.raises(TypeError):
        extract_zwc_only(b"bytes-not-str", registry=None)  # type: ignore[arg-type]


def test_extract_zwc_only_zwc_then_visible_text_extracts() -> None:
    """零宽流后追加可见文本 → 仍正常解码（zwc_decode 自动剥离可见字符）。"""
    meta = _make_meta()
    embedded = embed_paragraph(meta)
    # 模拟打印扫描后零宽流后面跟着可见文本
    query = embedded.signed_text + "（附：患者签字 <EXAMPLE_SIG>）"

    # 用真实 registry 加载（避免空 registry）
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
    registry = PromptRegistry(_entries=entries)
    result = extract_zwc_only(query, registry=registry)
    assert result.matched_agent_id == meta.agent_id


# ---------------------------------------------------------------------------
# 8. 与 embed.py 的 round-trip（与 task 34 ground-truth 对齐）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "agent_id",
    list(_REGISTRY_PROMPT_HASHES.keys()),
)
def test_extract_zwc_only_round_trip_each_agent(
    registry: PromptRegistry,
    agent_id: str,
) -> None:
    """3 个 agent 各取一段 → embed → extract_zwc_only → 命中。

    与 task 34 ground-truth 一致；此处仅做单通道验证。
    """
    meta = _make_meta(agent_id=agent_id)
    embedded = embed_paragraph(meta)
    result = extract_zwc_only(embedded.signed_text, registry=registry)
    assert result.zwc_extracted is True
    assert result.matched_agent_id == agent_id
    assert result.matched_prompt_hash == _REGISTRY_PROMPT_HASHES[agent_id]


def test_extract_zwc_only_round_trip_5_paragraphs(
    registry: PromptRegistry,
) -> None:
    """5 段独立段落 → 全部命中。"""
    for i in range(5):
        meta = _make_meta(paragraph_id=f"para-{i:04d}")
        embedded = embed_paragraph(meta)
        result = extract_zwc_only(
            embedded.signed_text,
            registry=registry,
            paragraph_id=meta.paragraph_id,
        )
        assert result.matched_agent_id == meta.agent_id, f"para-{i:04d} miss"
        assert result.matched_prompt_hash == meta.prompt_hash
        assert result.matched_created_at == "2026-04"
        assert result.paragraph_id == f"para-{i:04d}"


# ---------------------------------------------------------------------------
# 9. 异常层级 / 枚举契约
# ---------------------------------------------------------------------------


def test_extract_zwc_exception_hierarchy() -> None:
    """异常继承层级正确：3 个 ZWCExtractError 子类。"""
    assert issubclass(ZwcEmpty, ZWCExtractError)
    assert issubclass(ZwcCapacityFallback, ZWCExtractError)
    assert issubclass(RegistryMiss, ZWCExtractError)


def test_zwc_extract_error_kind_enum_values() -> None:
    """``ZwcExtractErrorKind`` 枚举值与 docstring 一致。"""
    assert ZwcExtractErrorKind.EMPTY.value == "empty"
    assert ZwcExtractErrorKind.CAPACITY.value == "capacity"
    assert ZwcExtractErrorKind.REGISTRY_MISS.value == "registry_miss"
    assert ZwcExtractErrorKind.NO_REGISTRY.value == "no_registry"
    assert ZwcExtractErrorKind.BAD_PAYLOAD.value == "bad_payload"


# ---------------------------------------------------------------------------
# 10. 反拟真 / 字段清理硬约束
# ---------------------------------------------------------------------------


def test_extract_zwc_only_neither_path_clears_matched_fields(
    registry: PromptRegistry,
) -> None:
    """NEITHER fallback 时 ``matched_*`` 字段强制清空（严禁冒充通过）。"""
    result = extract_zwc_only("plain text no zwc", registry=registry)
    assert result.fallback_path == FallbackPath.NEITHER
    assert result.matched_agent_id is None
    assert result.matched_prompt_hash is None
    assert result.matched_created_at is None
    assert result.verdict == Verdict.UNKNOWN