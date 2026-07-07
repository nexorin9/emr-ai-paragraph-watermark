"""tests/test_fhir_adapter.py · task 27 测试。

覆盖：
    * to_fhir_document_reference / from_fhir_query round-trip；
    * 5 个 AI 水印扩展序列化与反序列化一致；
    * namespace 校验（非 AI 水印扩展 URL 抛 FHIRExtensionError）；
    * 缺字段抛 FHIRExtensionError；
    * fallback_path 反推正确（zwc / paraphrase / both / neither）。
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest

# 让 ``python tests/test_*.py`` 直接运行也能找到 ``emr_ai_watermark``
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
    EXPECTED_EXTENSION_URLS,
    EXT_AGENT_ID,
    EXT_PARAPHRASE_DIFF,
    EXT_PROMPT_HASH,
    EXT_SIGNATURE,
    EXT_ZWC_PAYLOAD,
    FHIR_AI_WATERMARK_NAMESPACE,
    FHIRExtensionError,
    from_fhir_query,
    to_fhir_document_reference,
)
from emr_ai_watermark.paraphrase import ParaphraseDiff  # noqa: E402


# ---------------------------------------------------------------------------
# fixtures：构造 EmbeddedParagraph
# ---------------------------------------------------------------------------


@pytest.fixture
def embedded_both() -> EmbeddedParagraph:
    """happy-path：双通道均成功 + 模拟签名（让 5 个扩展都能写入）。"""
    meta = make_demo_meta()
    emb = embed_paragraph(meta)
    # task 6 crypto.py 在生产链路会填充 signature；测试中手动塞一个合法 hex
    emb.signature = "a" * 128  # 64 字节签名 hex
    return emb


@pytest.fixture
def embedded_zwc_only() -> EmbeddedParagraph:
    """零宽成功；同义通道全部被医学词表覆盖 → paraphrase_only=False。"""
    meta = make_demo_meta()
    # 强制 paraphrase 通道不 swap
    emb = embed_paragraph(meta, _force_paraphrase_no_swap=True)
    emb.signature = "a" * 128
    return emb


@pytest.fixture
def embedded_neither() -> EmbeddedParagraph:
    """双通道均失败（zwc 强制失败 + paraphrase 不 swap）。"""
    meta = make_demo_meta()
    emb = embed_paragraph(
        meta, _force_paraphrase_no_swap=True, _force_zwc_failure=True
    )
    emb.signature = "a" * 128
    return emb


# ---------------------------------------------------------------------------
# 1) to_fhir_document_reference
# ---------------------------------------------------------------------------


def test_to_fhir_happy_path_produces_status_and_content(embedded_both):
    doc_dict = to_fhir_document_reference(embedded_both)

    assert doc_dict["status"] == "current"
    assert isinstance(doc_dict["content"], list)
    assert len(doc_dict["content"]) == 1
    attachment = doc_dict["content"][0]["attachment"]
    assert attachment["contentType"] == "text/plain"
    assert attachment["title"] == embedded_both.paragraph_id

    # base64(data) == encoded(signed_text)
    decoded = base64.b64decode(attachment["data"]).decode("utf-8")
    assert decoded == embedded_both.signed_text


def test_to_fhir_emits_all_five_extensions(embedded_both):
    doc_dict = to_fhir_document_reference(embedded_both)
    ext_urls = {e["url"] for e in doc_dict["extension"]}
    assert ext_urls == set(EXPECTED_EXTENSION_URLS)
    # 5 个 extension 一字不差
    assert len(doc_dict["extension"]) == 5


def test_to_fhir_extension_values_match_embedded(embedded_both):
    doc_dict = to_fhir_document_reference(embedded_both)
    ext_by_url = {e["url"]: e for e in doc_dict["extension"]}

    assert ext_by_url[EXT_ZWC_PAYLOAD]["valueString"] == embedded_both.zwc_payload
    assert ext_by_url[EXT_SIGNATURE]["valueString"] == embedded_both.signature
    assert ext_by_url[EXT_AGENT_ID]["valueString"] == embedded_both.agent_id
    assert ext_by_url[EXT_PROMPT_HASH]["valueString"] == embedded_both.prompt_hash

    diff_dict = json.loads(ext_by_url[EXT_PARAPHRASE_DIFF]["valueString"])
    assert diff_dict["before"] == list(embedded_both.paraphrase_diff.before)
    assert diff_dict["after"] == list(embedded_both.paraphrase_diff.after)


def test_to_fhir_uses_correct_namespace(embedded_both):
    doc_dict = to_fhir_document_reference(embedded_both)
    for ext in doc_dict["extension"]:
        assert ext["url"].startswith(FHIR_AI_WATERMARK_NAMESPACE + "#"), ext["url"]


def test_to_fhir_subject_reference_uses_hospital_id(embedded_both):
    doc_dict = to_fhir_document_reference(embedded_both)
    assert doc_dict["subject"]["reference"].startswith("Patient/")
    assert embedded_both.hospital_id in doc_dict["subject"]["reference"]


def test_to_fhir_zwc_only_still_has_all_5_extensions(embedded_zwc_only):
    doc_dict = to_fhir_document_reference(embedded_zwc_only)
    assert len(doc_dict["extension"]) == 5
    # zwc_only 仍然有 zwc_payload（可能为空），但 paraphrase_diff engine=none
    ext_by_url = {e["url"]: e for e in doc_dict["extension"]}
    diff_dict = json.loads(ext_by_url[EXT_PARAPHRASE_DIFF]["valueString"])
    assert diff_dict["before"] == []
    assert diff_dict["engine"] in {"none", "forced-no-swap"}


# ---------------------------------------------------------------------------
# 2) from_fhir_query
# ---------------------------------------------------------------------------


def test_from_fhir_round_trip_preserves_core_fields(embedded_both):
    doc_dict = to_fhir_document_reference(embedded_both)
    recovered = from_fhir_query(doc_dict)

    # 核心字段 round-trip 一致
    assert recovered.paragraph_id == embedded_both.paragraph_id
    assert recovered.agent_id == embedded_both.agent_id
    assert recovered.prompt_hash == embedded_both.prompt_hash
    assert recovered.signature == embedded_both.signature
    assert recovered.zwc_payload == embedded_both.zwc_payload
    assert recovered.signed_text == embedded_both.signed_text
    # paraphrase diff 重建一致
    assert tuple(recovered.paraphrase_diff.before) == tuple(
        embedded_both.paraphrase_diff.before
    )
    assert tuple(recovered.paraphrase_diff.after) == tuple(
        embedded_both.paraphrase_diff.after
    )


def test_from_fhir_round_trip_fallback_path(embedded_both, embedded_zwc_only, embedded_neither):
    for emb, expected in [
        (embedded_both, "both"),
        (embedded_zwc_only, "zwc_only"),
        (embedded_neither, "neither"),
    ]:
        doc_dict = to_fhir_document_reference(emb)
        recovered = from_fhir_query(doc_dict)
        # 注：fallback_path 字段是 str-Enum，str() 后比较
        assert recovered.fallback_path.value == expected, (
            f"expected fallback={expected} got {recovered.fallback_path.value}"
        )


def test_from_fhir_missing_extension_returns_empty_strings():
    """最小合法 FHIR payload（无 extension）应能解析，5 个 AI 字段留空。"""
    minimal_payload = {
        "resourceType": "DocumentReference",
        "status": "current",
        "content": [
            {
                "attachment": {
                    "contentType": "text/plain",
                    "title": "demo-min",
                    "data": base64.b64encode("hello".encode("utf-8")).decode("ascii"),
                }
            }
        ],
        "extension": [],
    }
    recovered = from_fhir_query(minimal_payload)

    assert recovered.paragraph_id == "demo-min"
    assert recovered.signed_text == "hello"
    assert recovered.zwc_payload == ""
    assert recovered.signature == ""
    assert recovered.agent_id == ""
    assert recovered.prompt_hash == ""
    assert recovered.fallback_path.value == "neither"


def test_from_fhir_rejects_non_text_plain_content_type():
    """contentType 不是 text/plain 时抛 FHIRExtensionError。"""
    bad_payload = {
        "resourceType": "DocumentReference",
        "status": "current",
        "content": [
            {
                "attachment": {
                    "contentType": "application/pdf",
                    "title": "demo",
                    "data": base64.b64encode(b"x").decode("ascii"),
                }
            }
        ],
        "extension": [],
    }
    with pytest.raises(FHIRExtensionError, match="text/plain"):
        from_fhir_query(bad_payload)


def test_from_fhir_rejects_non_ai_watermark_extension():
    """出现非 AI 水印 namespace 的扩展时抛 FHIRExtensionError。"""
    bad_payload = {
        "resourceType": "DocumentReference",
        "status": "current",
        "content": [
            {
                "attachment": {
                    "contentType": "text/plain",
                    "title": "demo",
                    "data": base64.b64encode(b"x").decode("ascii"),
                }
            }
        ],
        "extension": [
            {"url": "https://example.org/other-ns/foo", "valueString": "bad"},
        ],
    }
    with pytest.raises(FHIRExtensionError, match="非 AI 水印扩展 namespace"):
        from_fhir_query(bad_payload)


def test_from_fhir_rejects_missing_content():
    """content 为空时抛 FHIRExtensionError。"""
    with pytest.raises(FHIRExtensionError, match="content 为空"):
        from_fhir_query(
            {"resourceType": "DocumentReference", "status": "current", "content": []}
        )


def test_from_fhir_rejects_non_dict():
    with pytest.raises(FHIRExtensionError, match="payload 必须是 dict"):
        from_fhir_query("not a dict")  # type: ignore[arg-type]


def test_from_fhir_rejects_invalid_pydantic():
    """缺少 status 等必填字段时抛 FHIRExtensionError。"""
    with pytest.raises(FHIRExtensionError, match="Pydantic 解析失败"):
        from_fhir_query({"resourceType": "DocumentReference"})


def test_from_fhir_normalizes_prompt_hash_case():
    """prompt_hash 大写 hex 应被规范化为小写。"""
    doc_dict = {
        "resourceType": "DocumentReference",
        "status": "current",
        "content": [
            {
                "attachment": {
                    "contentType": "text/plain",
                    "title": "demo-case",
                    "data": base64.b64encode(b"x").decode("ascii"),
                }
            }
        ],
        "extension": [
            {
                "url": EXT_PROMPT_HASH,
                "valueString": "9F3C2E1A4B5D6F7081928374A5B6C7D8E9F0A1B2C3D4E5F60718293A4B5C6D7E",
            },
            {"url": EXT_AGENT_ID, "valueString": "agent-x-v1"},
            {"url": EXT_ZWC_PAYLOAD, "valueString": "abcdef"},
            {"url": EXT_SIGNATURE, "valueString": ""},
            {
                "url": EXT_PARAPHRASE_DIFF,
                "valueString": json.dumps(
                    {
                        "before": ["a"],
                        "after": ["b"],
                        "positions": [[0, 1]],
                        "engine": "rule",
                        "model_id": "",
                    }
                ),
            },
        ],
    }
    recovered = from_fhir_query(doc_dict)
    assert recovered.prompt_hash == (
        "9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e"
    )


def test_from_fhir_invalid_prompt_hash_cleared():
    """非 64 字符 hex 的 prompt_hash 应被清空（容错而非冒充通过）。"""
    doc_dict = {
        "resourceType": "DocumentReference",
        "status": "current",
        "content": [
            {
                "attachment": {
                    "contentType": "text/plain",
                    "title": "demo-bad-hash",
                    "data": base64.b64encode(b"x").decode("ascii"),
                }
            }
        ],
        "extension": [
            {"url": EXT_PROMPT_HASH, "valueString": "not-hex"},
        ],
    }
    recovered = from_fhir_query(doc_dict)
    assert recovered.prompt_hash == ""


# ---------------------------------------------------------------------------
# 3) 端到端：to → from → 关键字段再次比对
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("force_no_swap", [False, True])
@pytest.mark.parametrize("force_zwc_fail", [False, True])
def test_round_trip_for_all_4_fallback_paths(force_no_swap, force_zwc_fail):
    """4 路径降级（both / zwc_only / paraphrase_only / neither）round-trip 一致。"""
    meta = make_demo_meta(paragraph_id="para-4path")
    emb = embed_paragraph(
        meta,
        _force_paraphrase_no_swap=force_no_swap,
        _force_zwc_failure=force_zwc_fail,
    )

    doc_dict = to_fhir_document_reference(emb)
    recovered = from_fhir_query(doc_dict)

    # 4 路径中至少保证下面核心字段一致
    assert recovered.paragraph_id == emb.paragraph_id
    assert recovered.agent_id == emb.agent_id
    assert recovered.signed_text == emb.signed_text
    assert recovered.zwc_payload == emb.zwc_payload
    assert recovered.signature == emb.signature


def test_paraphrase_diff_paraphrase_only_path_round_trip():
    """paraphrase_only 路径：zwc_payload 为空但 paraphrase_diff 非空。"""
    meta = make_demo_meta(paragraph_id="para-pp-only")
    # 强制 zwc 失败 → 仅 paraphrase 通道生效
    emb = embed_paragraph(meta, _force_zwc_failure=True)
    # 此时 fallback_path 应该是 paraphrase_only
    assert emb.fallback_path == FallbackPath.PARAPHRASE_ONLY

    doc_dict = to_fhir_document_reference(emb)
    recovered = from_fhir_query(doc_dict)
    assert recovered.fallback_path.value == "paraphrase_only"
    assert recovered.zwc_payload == ""
    assert tuple(recovered.paraphrase_diff.before) == tuple(
        emb.paraphrase_diff.before
    )