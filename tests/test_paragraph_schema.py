"""tests/test_paragraph_schema.py · task 28 测试。

覆盖：
    * ``meta_to_fhir_extension`` / ``meta_from_fhir_extension`` round-trip；
    * 必填字段缺失抛 ``SchemaFieldError``；
    * prompt_hash 格式校验（非 64 hex / 空 / 非小写 → 抛错）；
    * text 必须非空（data 契约）；
    * ParagraphMeta frozen 不可改字段（``SchemaFrozenViolationError``）；
    * 与 fhir_adapter 共存（combined extension 同时含 paragraph-meta 与 ai-watermark 命名空间）；
    * 与 mock EMR server ``POST /DocumentReference`` 端到端：merged extension 字段完整。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from emr_ai_watermark.embed import (  # noqa: E402
    EmbeddedParagraph,
    FallbackPath,
    embed_paragraph,
    make_demo_meta,
)
from emr_ai_watermark.fhir_adapter import (  # noqa: E402
    EXT_AGENT_ID as EXT_AI_AGENT_ID,
    EXT_PROMPT_HASH as EXT_AI_PROMPT_HASH,
    EXT_SIGNATURE as EXT_AI_SIGNATURE,
    EXT_ZWC_PAYLOAD as EXT_AI_ZWC_PAYLOAD,
    EXT_PARAPHRASE_DIFF as EXT_AI_PARAPHRASE_DIFF,
    FHIR_AI_WATERMARK_NAMESPACE,
)
from emr_ai_watermark.paragraph_schema import (  # noqa: E402
    EXPECTED_META_EXTENSION_URLS,
    EXT_AGENT_ID,
    EXT_CREATED_AT,
    EXT_HOSPITAL_ID,
    EXT_PARAGRAPH_ID,
    EXT_PROMPT_HASH,
    EXT_SIGNING_KEY_REF,
    EXT_TEXT,
    FHIR_PARAGRAPH_META_NAMESPACE,
    ParagraphMeta,
    REQUIRED_META_FIELDS,
    SchemaFieldError,
    SchemaFrozenViolationError,
    assert_placeholder_safe,
    build_combined_extension,
    ensure_frozen_or_raise,
    meta_from_fhir_extension,
    meta_to_fhir_extension,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_meta() -> ParagraphMeta:
    """happy-path 段落元数据，全部字段填写，占位符符合反拟真纪律。"""
    return ParagraphMeta(
        paragraph_id="para-test-001",
        text="患者入院后第3天出现低热，咳嗽较前加重。",
        agent_id="agent-rug-check-v1.7",
        prompt_hash="9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e",
        hospital_id="H-<EXAMPLE_HOSPITAL>",
        created_at="2026-04-12T09:18:33+08:00",
        signing_key_ref="priv/ed25519-20260412.pem",
    )


@pytest.fixture
def embedded_sample(sample_meta: ParagraphMeta) -> EmbeddedParagraph:
    """happy-path 嵌入段落；签名留空由本测试无关字段填。"""
    emb = embed_paragraph(sample_meta)
    emb.signature = "a" * 128  # 64 字节 hex 占位
    return emb


# ---------------------------------------------------------------------------
# 命名空间与常量自检
# ---------------------------------------------------------------------------


class TestNamespaceConstants:
    def test_namespace_url(self) -> None:
        assert FHIR_PARAGRAPH_META_NAMESPACE == "https://example.org/fhir/paragraph-meta"

    def test_namespace_orthogonal_to_ai_watermark(self) -> None:
        """与 fhir_adapter 的 AI watermark 命名空间严格不冲突。"""
        assert FHIR_PARAGRAPH_META_NAMESPACE != FHIR_AI_WATERMARK_NAMESPACE
        # 7 个段落字段的 url 都不在 AI 水印 5 个 URL 中
        ai_urls = {
            EXT_AI_AGENT_ID,
            EXT_AI_PROMPT_HASH,
            EXT_AI_SIGNATURE,
            EXT_AI_ZWC_PAYLOAD,
            EXT_AI_PARAPHRASE_DIFF,
        }
        para_urls = set(EXPECTED_META_EXTENSION_URLS)
        assert ai_urls.isdisjoint(para_urls)

    def test_expected_urls_count(self) -> None:
        """7 个元数据扩展 URL（不与 AI watermark 重复）。"""
        assert len(EXPECTED_META_EXTENSION_URLS) == 7
        assert len(REQUIRED_META_FIELDS) == 6  # signing_key_ref 默认空串，不在必填


# ---------------------------------------------------------------------------
# meta_to_fhir_extension
# ---------------------------------------------------------------------------


class TestMetaToFhirExtension:
    def test_returns_seven_extensions(self, sample_meta: ParagraphMeta) -> None:
        exts = meta_to_fhir_extension(sample_meta)
        assert len(exts) == 7

    def test_extension_urls_strict(self, sample_meta: ParagraphMeta) -> None:
        exts = meta_to_fhir_extension(sample_meta)
        urls = [e["url"] for e in exts]
        assert urls == list(EXPECTED_META_EXTENSION_URLS)

    def test_extension_values_match(self, sample_meta: ParagraphMeta) -> None:
        exts = meta_to_fhir_extension(sample_meta)
        by_field = {e["url"].split("#", 1)[1]: e["valueString"] for e in exts}
        assert by_field["paragraph-id"] == sample_meta.paragraph_id
        assert by_field["text"] == sample_meta.text
        assert by_field["agent-id"] == sample_meta.agent_id
        assert by_field["prompt-hash"] == sample_meta.prompt_hash.lower()
        assert by_field["hospital-id"] == sample_meta.hospital_id
        assert by_field["created-at"] == sample_meta.created_at
        assert by_field["signing-key-ref"] == sample_meta.signing_key_ref

    def test_prompt_hash_uppercase_normalized_lowercase(
        self, sample_meta: ParagraphMeta
    ) -> None:
        # 通过 object.__setattr__ 绕过 __post_init__ 大小写校验 — 测「序列化时归一」
        object.__setattr__(sample_meta, "prompt_hash", sample_meta.prompt_hash.upper())
        exts = meta_to_fhir_extension(sample_meta)
        zwc_field = next(e for e in exts if e["url"] == EXT_PROMPT_HASH)
        assert zwc_field["valueString"] == sample_meta.prompt_hash.lower()

    def test_signing_key_ref_empty_still_emitted(
        self, sample_meta: ParagraphMeta
    ) -> None:
        """signing_key_ref 即便为空，也写入 '' 字段（与 fhir_adapter 的「缺字段不写」不同）。"""
        # 通过 object.__setattr__ 把 signing_key_ref 改为空字符串
        object.__setattr__(sample_meta, "signing_key_ref", "")
        exts = meta_to_fhir_extension(sample_meta)
        signing_ext = next(e for e in exts if e["url"] == EXT_SIGNING_KEY_REF)
        assert signing_ext["valueString"] == ""

    def test_invalid_prompt_hash_rejected(self, sample_meta: ParagraphMeta) -> None:
        # 通过 object.__setattr__ 绕过 frozen + 字段长度校验，专注测「序列化时 64 hex 校验」
        object.__setattr__(sample_meta, "prompt_hash", "deadbeef")
        with pytest.raises(SchemaFieldError, match="prompt_hash"):
            meta_to_fhir_extension(sample_meta)

    def test_empty_text_rejected(self, sample_meta: ParagraphMeta) -> None:
        # 通过 object.__setattr__ 绕过 __post_init__ 校验
        object.__setattr__(sample_meta, "text", "   ")
        with pytest.raises(SchemaFieldError, match="text"):
            meta_to_fhir_extension(sample_meta)


# ---------------------------------------------------------------------------
# meta_from_fhir_extension
# ---------------------------------------------------------------------------


class TestMetaFromFhirExtension:
    def test_round_trip(self, sample_meta: ParagraphMeta) -> None:
        exts = meta_to_fhir_extension(sample_meta)
        recovered = meta_from_fhir_extension(exts)
        assert recovered == sample_meta

    def test_round_trip_demo_meta(self) -> None:
        meta = make_demo_meta()
        exts = meta_to_fhir_extension(meta)
        recovered = meta_from_fhir_extension(exts)
        assert recovered == meta

    def test_skip_unknown_namespace(self, sample_meta: ParagraphMeta) -> None:
        """含其他命名空间字段时不抛错，自动跳过。"""
        exts = meta_to_fhir_extension(sample_meta)
        exts.append(
            {
                "url": "https://other.example.org/fhir/whatever#foo",
                "valueString": "bar",
            }
        )
        recovered = meta_from_fhir_extension(exts)
        assert recovered == sample_meta

    def test_missing_required_field_raises(self, sample_meta: ParagraphMeta) -> None:
        exts = meta_to_fhir_extension(sample_meta)
        # 去掉 EXT_TEXT（必填）
        exts = [e for e in exts if e["url"] != EXT_TEXT]
        with pytest.raises(SchemaFieldError, match="必填字段缺失"):
            meta_from_fhir_extension(exts)

    def test_missing_hospital_id_raises(self, sample_meta: ParagraphMeta) -> None:
        exts = [
            e for e in meta_to_fhir_extension(sample_meta) if e["url"] != EXT_HOSPITAL_ID
        ]
        with pytest.raises(SchemaFieldError, match="hospital-id"):
            meta_from_fhir_extension(exts)

    def test_invalid_prompt_hash_raises(self, sample_meta: ParagraphMeta) -> None:
        exts = meta_to_fhir_extension(sample_meta)
        # 篡改 prompt_hash 为非法 hex
        for e in exts:
            if e["url"] == EXT_PROMPT_HASH:
                e["valueString"] = "ZZ" + e["valueString"][2:]
        with pytest.raises(SchemaFieldError, match="prompt_hash"):
            meta_from_fhir_extension(exts)

    def test_empty_text_raises(self, sample_meta: ParagraphMeta) -> None:
        exts = meta_to_fhir_extension(sample_meta)
        for e in exts:
            if e["url"] == EXT_TEXT:
                e["valueString"] = "   "
        with pytest.raises(SchemaFieldError, match="text"):
            meta_from_fhir_extension(exts)

    def test_none_extensions_treated_as_empty(self, sample_meta: ParagraphMeta) -> None:
        with pytest.raises(SchemaFieldError, match="必填字段缺失"):
            meta_from_fhir_extension(None)

    def test_ext_dict_non_dict_entries_skipped(self, sample_meta: ParagraphMeta) -> None:
        """混合合法 + 非 dict 元素时，非 dict 被跳过，合法字段照常解析。"""
        exts = meta_to_fhir_extension(sample_meta)
        exts.append("not-a-dict")  # type: ignore[arg-type]
        recovered = meta_from_fhir_extension(exts)
        assert recovered == sample_meta


# ---------------------------------------------------------------------------
# frozen 守护
# ---------------------------------------------------------------------------


class TestFrozenGuard:
    def test_frozen_meta_blocks_attribute_set(self, sample_meta: ParagraphMeta) -> None:
        with pytest.raises((AttributeError, Exception)) as excinfo:
            sample_meta.paragraph_id = "para-mutated"  # type: ignore[misc]
        # FrozenInstanceError 子类 AttributeError
        assert "frozen" in str(excinfo.value).lower() or "FrozenInstanceError" in type(
            excinfo.value
        ).__name__

    def test_ensure_frozen_or_raise_does_not_crash_clean(
        self, sample_meta: ParagraphMeta
    ) -> None:
        """正常 frozen 实例无需「写字段」也能通过确保操作。"""
        # 不应抛错
        ensure_frozen_or_raise(sample_meta)

    def test_ensure_frozen_or_raise_with_mutator_helper(self) -> None:
        """构造一个非 frozen dataclass 实例 —— ensure_frozen_or_raise 应抛 SchemaFrozenViolationError。"""
        from dataclasses import dataclass as _dc

        @_dc
        class Mutable:
            x: int = 1

        m = Mutable()
        with pytest.raises(SchemaFrozenViolationError, match="frozen"):
            ensure_frozen_or_raise(m)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 与 fhir_adapter 共存：build_combined_extension
# ---------------------------------------------------------------------------


class TestBuildCombinedExtension:
    def test_meta_only_no_embedded(self, sample_meta: ParagraphMeta) -> None:
        exts = build_combined_extension(sample_meta, embedded=None)
        assert len(exts) == 7
        urls = {e["url"] for e in exts}
        assert urls == set(EXPECTED_META_EXTENSION_URLS)

    def test_meta_plus_embedded(self, sample_meta: ParagraphMeta, embedded_sample: EmbeddedParagraph) -> None:
        exts = build_combined_extension(sample_meta, embedded=embedded_sample)
        urls = [e["url"] for e in exts]
        # 7 段元数据
        assert sum(1 for u in urls if u in set(EXPECTED_META_EXTENSION_URLS)) == 7
        # ≥1 个 AI 水印扩展
        ai_count = sum(1 for u in urls if u.startswith(FHIR_AI_WATERMARK_NAMESPACE))
        assert ai_count >= 1, f"未发现 AI 水印扩展，urls={urls}"

    def test_no_duplicate_urls(self, sample_meta: ParagraphMeta, embedded_sample: EmbeddedParagraph) -> None:
        """combined 列表 URL 无重复（含两个 namespace 都算）。"""
        exts = build_combined_extension(sample_meta, embedded=embedded_sample)
        urls = [e["url"] for e in exts]
        assert len(urls) == len(set(urls)), f"duplicate urls in {urls}"


# ---------------------------------------------------------------------------
# 反拟真纪律
# ---------------------------------------------------------------------------


class TestAntiRealism:
    def test_clean_sample_passes(self, sample_meta: ParagraphMeta) -> None:
        assert_placeholder_safe(sample_meta)

    @pytest.mark.parametrize(
        "bad_value, hint",
        [
            ("BATCH-2024-12-X", "BATCH-"),
            ("LOT-A001", "LOT-"),
            ("EXP-2025-01-15", "EXP-"),
        ],
    )
    def test_batch_style_id_rejected(
        self, sample_meta: ParagraphMeta, bad_value: str, hint: str
    ) -> None:
        object.__setattr__(sample_meta, "hospital_id", bad_value)
        with pytest.raises(SchemaFieldError, match=hint):
            assert_placeholder_safe(sample_meta)

    def test_long_digits_rejected(self, sample_meta: ParagraphMeta) -> None:
        object.__setattr__(sample_meta, "hospital_id", "H-12345678")
        with pytest.raises(SchemaFieldError, match="连续数字"):
            assert_placeholder_safe(sample_meta)


# ---------------------------------------------------------------------------
# 与 mock EMR 协同（端到端）
# ---------------------------------------------------------------------------


class TestMockEMRIntegration:
    """bridge → DocumentReferenceStore 的最小集成（不依赖真实 uvicorn）。

    关键边界：mock EMR 当前版本（task 11）只接受特定 ``DocumentReferenceBody``
    schema，它会**自己**通过 ``_build_extension(body)`` 构造 ai-watermark 命名
    空间扩展，**不**消费请求体里的 ``extension`` 字段。因此：
    * 「POST 通过」验证 mock EMR 接受含元数据的 body；
    * 「combined extension 形态」验证本模块的输出可以作为任意 FHIR 客户端
      的 ``extension`` 字段；
    * 「端到端 namespace 正交」验证本模块的 7 个 paragraph-meta 扩展
      与 mock EMR 的 6 个 ai-watermark 扩展**互不干扰**（命名空间不冲突）。
    """

    def test_combined_extension_shape(
        self, sample_meta: ParagraphMeta, embedded_sample: EmbeddedParagraph
    ) -> None:
        """combined_extension 全部 dict 形态、URL 与 valueString 字段齐备。"""
        exts = build_combined_extension(sample_meta, embedded=embedded_sample)
        for ext in exts:
            assert isinstance(ext, dict), f"extension 非 dict: {ext!r}"
            assert isinstance(ext.get("url"), str)
            assert "valueString" in ext

    def test_combined_extension_two_namespaces(
        self, sample_meta: ParagraphMeta, embedded_sample: EmbeddedParagraph
    ) -> None:
        """combined 同时含 paragraph-meta（7 个）与 ai-watermark（≥1 个），无重复 URL。"""
        exts = build_combined_extension(sample_meta, embedded=embedded_sample)
        para_urls = {e["url"] for e in exts if e["url"].startswith(FHIR_PARAGRAPH_META_NAMESPACE)}
        ai_urls = {e["url"] for e in exts if e["url"].startswith(FHIR_AI_WATERMARK_NAMESPACE)}
        assert len(para_urls) == 7
        assert len(ai_urls) >= 1
        assert para_urls.isdisjoint(ai_urls)

    def test_post_to_mock_emr_server(
        self, sample_meta: ParagraphMeta, embedded_sample: EmbeddedParagraph
    ) -> None:
        """真实 POST 到 mock EMR /DocumentReference；响应包含 ai-watermark 扩展。"""
        from fastapi.testclient import TestClient

        from mock_emr.server import create_app

        client = TestClient(create_app())
        body = _build_mock_emr_body(sample_meta, embedded_sample)
        resp = client.post("/DocumentReference", json=body)
        assert resp.status_code == 201, resp.text
        data = resp.json()
        # mock EMR 自构 ai-watermark 扩展（task 11 协议），不暴露 paragraph-meta
        ext_urls = [e["url"] for e in data.get("extension", [])]
        ai_count = sum(1 for u in ext_urls if u.startswith(FHIR_AI_WATERMARK_NAMESPACE))
        assert ai_count >= 1, f"mock EMR 未返回 ai-watermark 扩展，urls={ext_urls}"
        # paragraph_id 与 prompt_hash 一致
        assert data["paragraph_id"] == sample_meta.paragraph_id
        assert data["prompt_hash"] == sample_meta.prompt_hash
        assert data["hospital_id"] == sample_meta.hospital_id


def _build_mock_emr_body(meta: ParagraphMeta, embedded: EmbeddedParagraph) -> dict:
    """构造 mock EMR POST body — 与 mock_emr.DocumentReferenceBody 字段对齐。"""
    from emr_ai_watermark.embed import embedded_to_dict as _etd

    base = _etd(embedded)
    # 把 meta 字段写入顶层（mock EMR 接受这些字段）
    base["paragraph_id"] = meta.paragraph_id
    base["agent_id"] = meta.agent_id
    base["prompt_hash"] = meta.prompt_hash
    base["hospital_id"] = meta.hospital_id
    base["created_at"] = meta.created_at
    return base


# ---------------------------------------------------------------------------
# 默认入口 pytest 自检
# ---------------------------------------------------------------------------


def test_module_imports_cleanly() -> None:
    """模块级 __all__ 与公开 API 一致。"""
    from emr_ai_watermark import paragraph_schema

    expected = {
        "FHIR_PARAGRAPH_META_NAMESPACE",
        "EXPECTED_META_EXTENSION_URLS",
        "ParagraphMeta",
        "EmbeddedParagraph",
        "SchemaFieldError",
        "meta_to_fhir_extension",
        "meta_from_fhir_extension",
        "ensure_frozen_or_raise",
        "build_combined_extension",
        "assert_placeholder_safe",
    }
    for name in expected:
        assert name in paragraph_schema.__all__, f"missing {name}"
