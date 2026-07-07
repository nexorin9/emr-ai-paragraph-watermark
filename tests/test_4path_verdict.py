"""M9 · 4 路径 verdict 验证器 + 越权改写检测单元（test_4path_verdict.py）。

覆盖矩阵（4 路径 × 5 happy + 5 sad = 40 测试）：

1. ``fallback_path == BOTH``             → GREEN (happy) / RED (sad)
2. ``fallback_path == ZWC_ONLY``         → YELLOW (happy) / RED (sad)
3. ``fallback_path == PARAPHRASE_ONLY``  → YELLOW (happy) / RED (sad)
4. ``fallback_path == NEITHER``          → UNKNOWN (happy) / RED (sad)

分级判定表（与 spec.md §5 + verify.py ``_level_for`` 对齐）：

============================  =====================  ==================
fallback_path                 signature_valid=True    signature_valid=False
============================  =====================  ==================
``both``                      GREEN                   RED (短路)
``zwc_only``                  YELLOW                  RED (短路)
``paraphrase_only``           YELLOW                  RED (短路)
``neither``                   UNKNOWN                 RED (短路)
============================  =====================  ==================

「不冒充通过」硬约束
===================

* NEITHER + sig=True → UNKNOWN（严禁 GREEN / YELLOW 冒充通过）
* sig 任何形式无效 → RED 短路
* 任何 channel 触发越权改写 → RED 短路
* zwc bit 1 字节替换 → RED 短路

测试设计要点
============

* **happy 路径**：原文 + 嵌入 + 用与 ``extract`` 返回对齐的 created_at
  （YYYY-MM）签名 → verify_with_verdict 返回预期 verdict
* **sad 路径**：对 sig 做 5 种典型破坏（hex 篡改 / 非法 hex / key 不匹配 /
  allow_list 不匹配 / pubkey 文件缺失）→ 一律 RED
* **neither happy**：必须先用与 derived expected_payload 对齐的「全空
  payload」签名，才能得到 UNKNOWN 而非 RED
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from emr_ai_watermark.crypto import (
    canonical_payload,
    ed25519_keygen,
    ed25519_sign,
)
from emr_ai_watermark.embed import (
    EmbeddedParagraph,
    FallbackPath,
    ParagraphMeta,
    embed_paragraph,
)
from emr_ai_watermark.extract import Verdict
from emr_ai_watermark.paraphrase import ParaphraseDiff
from emr_ai_watermark.registry import PromptRegistry, RegistryEntry
from emr_ai_watermark.verdict import (
    VerdictConfigError,
    VerdictDetail,
    _detect_zwc_bit_tamper,
    verify_with_verdict,
    verify_with_verdict_detail,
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
    """内存构造 3-agent PromptRegistry。"""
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
def keypair(tmp_path: Path):
    """生成 Ed25519 密钥对。"""
    pair = ed25519_keygen(tmp_path)
    return {
        "private_path": pair.private_path,
        "public_path": pair.public_path,
        "public_fp_hex": pair.public_fp_hex,
    }


@pytest.fixture
def other_keypair(tmp_path: Path):
    """第二把 Ed25519 密钥对（用于「签名 key 不匹配」红牌用例）。"""
    pair = ed25519_keygen(tmp_path / "other")
    return {
        "private_path": pair.private_path,
        "public_path": pair.public_path,
        "public_fp_hex": pair.public_fp_hex,
    }


def _make_meta(
    agent_id: str = "agent-rug-check-v1.7",
    prompt_hash: str | None = None,
    paragraph_id: str = "para-001",
    created_at: str = "2026-04-12T09:18:33+08:00",
    text: str | None = None,
) -> ParagraphMeta:
    """构造测试用 ParagraphMeta（带 64 字符占位 prompt_hash）。"""
    if prompt_hash is None:
        prompt_hash = _REGISTRY_PROMPT_HASHES[agent_id]
    if text is None:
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


_YEAR_MONTH_RE = re.compile(r"(\d{4})-(\d{2})")


def _extract_year_month(iso_or_dash: str) -> str:
    """从 ISO 8601 或 YYYY-MM 字符串中提取 YYYY-MM。"""
    m = _YEAR_MONTH_RE.search(iso_or_dash or "")
    return m.group(0) if m else ""


def _sign_embedded(
    pair: dict,
    embedded: EmbeddedParagraph,
) -> EmbeddedParagraph:
    """对 embedded.signed_text 用 YYYY-MM created_at 签名（与 extract 对齐）。

    extract.matched_created_at 仅返回 YYYY-MM（因为零宽通道只编码 2 字节
    月份），所以签名方必须用 YYYY-MM 才能让 verify_with_verdict 的 derived
    expected_payload 与原始签名 payload 一致。
    """
    payload_meta = {
        "paragraph_id": embedded.paragraph_id,
        "signed_text": embedded.signed_text,
        "agent_id": embedded.agent_id,
        "prompt_hash": embedded.prompt_hash,
        "created_at": _extract_year_month(embedded.created_at),
    }
    payload_bytes = canonical_payload(payload_meta)
    sig = ed25519_sign(pair["private_path"], payload_bytes)
    embedded.signature = sig
    return embedded


def _sign_payload(
    pair: dict,
    paragraph_id: str,
    signed_text: str,
    agent_id: str = "",
    prompt_hash: str = "",
    created_at: str = "",
) -> str:
    """构造并签 payload（用于 neither path 测试：所有字段可空）。"""
    payload_meta = {
        "paragraph_id": paragraph_id,
        "signed_text": signed_text,
        "agent_id": agent_id,
        "prompt_hash": prompt_hash,
        "created_at": created_at,
    }
    payload_bytes = canonical_payload(payload_meta)
    return ed25519_sign(pair["private_path"], payload_bytes)


# ===========================================================================
# TestBothPath — fallback_path=BOTH → GREEN (happy) / RED (sad)
# ===========================================================================


class TestBothPath:
    """``fallback_path == BOTH``：双通道均命中 → GREEN（签名通过）/ RED（签名失败）。"""

    def test_happy_default_meta(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """默认嵌入 → 双通道 → 签名通过 → GREEN。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta)
        assert embedded.fallback_path == FallbackPath.BOTH
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
        )
        assert verdict == Verdict.GREEN

    def test_happy_custom_paragraph_id(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """自定义 paragraph_id + 双通道 → GREEN。"""
        meta = _make_meta(paragraph_id="para-custom-both-001")
        embedded = embed_paragraph(meta)
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
        )
        assert verdict == Verdict.GREEN

    def test_happy_with_allowed_pub_fps(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """allowed_pub_fingerprints 包含当前公钥 → GREEN。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta)
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
            allowed_pub_fingerprints={keypair["public_fp_hex"]},
        )
        assert verdict == Verdict.GREEN

    def test_happy_antibiotic_agent(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """换 agent_id → 仍然 GREEN（验证多 agent 兼容）。"""
        meta = _make_meta(agent_id="agent-antibiotic-v0.9")
        embedded = embed_paragraph(meta)
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
        )
        assert verdict == Verdict.GREEN

    def test_happy_detail_version(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """detail 版返回完整 VerdictDetail（含 zwc_bit_tampered=False 等）。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta)
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        detail = verify_with_verdict_detail(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
        )
        assert isinstance(detail, VerdictDetail)
        assert detail.verdict == Verdict.GREEN
        assert detail.signature_valid is True
        assert detail.zwc_extracted is True
        assert detail.paraphrase_extracted is True
        assert detail.fallback_path == FallbackPath.BOTH
        assert detail.zwc_bit_tampered is False
        assert detail.matched_agent_id == "agent-rug-check-v1.7"
        assert detail.matched_created_at == "2026-04"
        assert detail.zwc_payload_hex == detail.expected_zwc_payload_hex

    def test_sad_signature_tampered(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """签名 hex 最后 1 位替换 → RED（key 不匹配）。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta)
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        sig = embedded.signature
        tampered = sig[:-1] + ("0" if sig[-1] != "0" else "1")

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=tampered,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
        )
        assert verdict == Verdict.RED

    def test_sad_invalid_hex_signature(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """非法 hex signature → RED（验签异常转 sig_valid=False）。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature="not-a-hex-signature",
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
        )
        assert verdict == Verdict.RED

    def test_sad_signature_key_mismatch(
        self, registry: PromptRegistry, keypair: dict, other_keypair: dict
    ) -> None:
        """pair_a 签 + pair_b 公钥验 → RED（pubkey 不匹配）。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta)
        embedded = _sign_embedded(keypair, embedded)  # pair_a 签
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=other_keypair["public_path"],  # pair_b 公钥验
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
        )
        assert verdict == Verdict.RED

    def test_sad_allow_list_mismatch(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """allowed_pub_fps 不含当前公钥 → RED（短路 allow_list_mismatch）。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta)
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
            allowed_pub_fingerprints={"deadbeef" * 8},
        )
        assert verdict == Verdict.RED

    def test_sad_pubkey_missing(
        self, registry: PromptRegistry, keypair: dict, tmp_path: Path
    ) -> None:
        """公钥文件不存在 → RED（pubkey_unreadable 短路）。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta)
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=tmp_path / "missing_pub.pem",
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
        )
        assert verdict == Verdict.RED


# ===========================================================================
# TestZwcOnlyPath — fallback_path=ZWC_ONLY → YELLOW (happy) / RED (sad)
# ===========================================================================


class TestZwcOnlyPath:
    """``fallback_path == ZWC_ONLY``：仅零宽命中 → YELLOW（签名通过）/ RED。"""

    def test_happy_default(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """paraphrase 强制 no-swap → zwc_only + 签名通过 → YELLOW。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)
        assert embedded.fallback_path == FallbackPath.ZWC_ONLY
        embedded = _sign_embedded(keypair, embedded)

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id=embedded.paragraph_id,
        )
        assert verdict == Verdict.YELLOW

    def test_happy_custom_paragraph_id(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """自定义 paragraph_id + zwc_only → YELLOW。"""
        meta = _make_meta(paragraph_id="para-zwc-only-001")
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)
        embedded = _sign_embedded(keypair, embedded)

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id=embedded.paragraph_id,
        )
        assert verdict == Verdict.YELLOW

    def test_happy_with_allowed_pub_fps(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """allow_list 匹配 → YELLOW。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)
        embedded = _sign_embedded(keypair, embedded)

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id=embedded.paragraph_id,
            allowed_pub_fingerprints={keypair["public_fp_hex"]},
        )
        assert verdict == Verdict.YELLOW

    def test_happy_nursing_agent(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """换 nursing agent + zwc_only → YELLOW。"""
        meta = _make_meta(agent_id="agent-nursing-decision-v1.2")
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)
        embedded = _sign_embedded(keypair, embedded)

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id=embedded.paragraph_id,
        )
        assert verdict == Verdict.YELLOW

    def test_happy_detail_version(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """detail 版返回完整字段（fallback=ZWC_ONLY, paraphrase_extracted=False）。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)
        embedded = _sign_embedded(keypair, embedded)

        detail = verify_with_verdict_detail(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id=embedded.paragraph_id,
        )
        assert isinstance(detail, VerdictDetail)
        assert detail.verdict == Verdict.YELLOW
        assert detail.signature_valid is True
        assert detail.zwc_extracted is True
        assert detail.paraphrase_extracted is False
        assert detail.fallback_path == FallbackPath.ZWC_ONLY
        assert detail.zwc_bit_tampered is False

    def test_sad_signature_tampered(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """签名 hex 1 位替换 → RED。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)
        embedded = _sign_embedded(keypair, embedded)
        sig = embedded.signature
        tampered = sig[:-1] + ("0" if sig[-1] != "0" else "1")

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=tampered,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id=embedded.paragraph_id,
        )
        assert verdict == Verdict.RED

    def test_sad_invalid_hex_signature(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """非法 hex signature → RED。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature="zzzz-not-hex",
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id=embedded.paragraph_id,
        )
        assert verdict == Verdict.RED

    def test_sad_signature_key_mismatch(
        self, registry: PromptRegistry, keypair: dict, other_keypair: dict
    ) -> None:
        """pair_a 签 + pair_b 公钥验 → RED。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)
        embedded = _sign_embedded(keypair, embedded)

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=other_keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id=embedded.paragraph_id,
        )
        assert verdict == Verdict.RED

    def test_sad_allow_list_mismatch(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """allow_list 不匹配 → RED。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)
        embedded = _sign_embedded(keypair, embedded)

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id=embedded.paragraph_id,
            allowed_pub_fingerprints={"fbadfbad" * 8},
        )
        assert verdict == Verdict.RED

    def test_sad_pubkey_missing(
        self, registry: PromptRegistry, keypair: dict, tmp_path: Path
    ) -> None:
        """公钥文件缺失 → RED。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_paraphrase_no_swap=True)
        embedded = _sign_embedded(keypair, embedded)

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=tmp_path / "no_pubkey_zwc.pem",
            registry=registry,
            known_diffs=None,
            paragraph_id=embedded.paragraph_id,
        )
        assert verdict == Verdict.RED


# ===========================================================================
# TestParaphraseOnlyPath — fallback_path=PARAPHRASE_ONLY → YELLOW / RED
# ===========================================================================


class TestParaphraseOnlyPath:
    """``fallback_path == PARAPHRASE_ONLY``：仅同义命中 → YELLOW（签名通过）/ RED。"""

    def test_happy_default(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """zwc 强制失败 + known_diffs 命中 → paraphrase_only + 签名通过 → YELLOW。

        注意：paraphrase_only 路径下 extract.matched_created_at 为 None，
        所以测试必须显式传入 created_at="2026-04" 才能让签名验证通过。
        """
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_zwc_failure=True)
        assert embedded.fallback_path == FallbackPath.PARAPHRASE_ONLY
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
            created_at="2026-04",
        )
        assert verdict == Verdict.YELLOW

    def test_happy_custom_paragraph_id(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """自定义 paragraph_id + paraphrase_only → YELLOW。"""
        meta = _make_meta(paragraph_id="para-para-only-001")
        embedded = embed_paragraph(meta, _force_zwc_failure=True)
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
            created_at="2026-04",
        )
        assert verdict == Verdict.YELLOW

    def test_happy_with_allowed_pub_fps(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """allow_list 匹配 → YELLOW。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_zwc_failure=True)
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
            created_at="2026-04",
            allowed_pub_fingerprints={keypair["public_fp_hex"]},
        )
        assert verdict == Verdict.YELLOW

    def test_happy_detail_version(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """detail 版：fallback=PARAPHRASE_ONLY / zwc_extracted=False / paraphrase_extracted=True。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_zwc_failure=True)
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        detail = verify_with_verdict_detail(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
            created_at="2026-04",
        )
        assert isinstance(detail, VerdictDetail)
        assert detail.verdict == Verdict.YELLOW
        assert detail.signature_valid is True
        assert detail.zwc_extracted is False
        assert detail.paraphrase_extracted is True
        assert detail.fallback_path == FallbackPath.PARAPHRASE_ONLY
        assert detail.matched_agent_id == "agent-rug-check-v1.7"

    def test_happy_multi_agent_registry(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """registry 含多 agent + known_diffs 只命中目标 → YELLOW。"""
        meta = _make_meta(agent_id="agent-antibiotic-v0.9")
        embedded = embed_paragraph(meta, _force_zwc_failure=True)
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
            created_at="2026-04",
        )
        assert verdict == Verdict.YELLOW

    def test_sad_signature_tampered(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """签名 1 位替换 → RED。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_zwc_failure=True)
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}
        sig = embedded.signature
        tampered = sig[:-1] + ("0" if sig[-1] != "0" else "1")

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=tampered,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
            created_at="2026-04",
        )
        assert verdict == Verdict.RED

    def test_sad_invalid_hex_signature(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """非法 hex → RED。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_zwc_failure=True)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature="not-hex-at-all",
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
            created_at="2026-04",
        )
        assert verdict == Verdict.RED

    def test_sad_signature_key_mismatch(
        self, registry: PromptRegistry, keypair: dict, other_keypair: dict
    ) -> None:
        """key 不匹配 → RED。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_zwc_failure=True)
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=other_keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
            created_at="2026-04",
        )
        assert verdict == Verdict.RED

    def test_sad_allow_list_mismatch(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """allow_list 不匹配 → RED。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_zwc_failure=True)
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
            created_at="2026-04",
            allowed_pub_fingerprints={"cafecafe" * 8},
        )
        assert verdict == Verdict.RED

    def test_sad_pubkey_missing(
        self, registry: PromptRegistry, keypair: dict, tmp_path: Path
    ) -> None:
        """pubkey 缺失 → RED。"""
        meta = _make_meta()
        embedded = embed_paragraph(meta, _force_zwc_failure=True)
        embedded = _sign_embedded(keypair, embedded)
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}

        verdict = verify_with_verdict(
            signed_text=embedded.signed_text,
            signature=embedded.signature,
            pub_key=tmp_path / "absent_pubkey_para.pem",
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
            created_at="2026-04",
        )
        assert verdict == Verdict.RED


# ===========================================================================
# TestNeitherPath — fallback_path=NEITHER → UNKNOWN (happy) / RED (sad)
# ===========================================================================


class TestNeitherPath:
    """``fallback_path == NEITHER``：双通道未命中 → UNKNOWN（不冒充通过）/ RED。"""

    def test_happy_plain_text_with_matching_sig(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """纯文本 + sig 匹配全空 expected → UNKNOWN（**严禁冒充通过**）。"""
        plain_text = "这是一段没有任何水印的纯文本内容。"
        sig = _sign_payload(
            keypair,
            paragraph_id="plain-neither-001",
            signed_text=plain_text,
            agent_id="",
            prompt_hash="",
            created_at="",
        )
        verdict = verify_with_verdict(
            signed_text=plain_text,
            signature=sig,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id="plain-neither-001",
        )
        assert verdict == Verdict.UNKNOWN

    def test_happy_empty_string(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """空字符串 + 匹配的 sig → UNKNOWN。"""
        plain_text = ""
        sig = _sign_payload(
            keypair,
            paragraph_id="plain-empty-001",
            signed_text=plain_text,
            agent_id="",
            prompt_hash="",
            created_at="",
        )
        verdict = verify_with_verdict(
            signed_text=plain_text,
            signature=sig,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id="plain-empty-001",
        )
        assert verdict == Verdict.UNKNOWN

    def test_happy_unrelated_text(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """不相关文本 → UNKNOWN。"""
        plain_text = "天气预报：今天晴，东南风 3-4 级。"
        sig = _sign_payload(
            keypair,
            paragraph_id="p-weather-001",
            signed_text=plain_text,
            agent_id="",
            prompt_hash="",
            created_at="",
        )
        verdict = verify_with_verdict(
            signed_text=plain_text,
            signature=sig,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id="p-weather-001",
        )
        assert verdict == Verdict.UNKNOWN

    def test_happy_no_known_diffs(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """known_diffs=None + 无水印文本 → UNKNOWN。"""
        plain_text = "无水印文本，无 known_diffs。"
        sig = _sign_payload(
            keypair,
            paragraph_id="p-nodiff-001",
            signed_text=plain_text,
            agent_id="",
            prompt_hash="",
            created_at="",
        )
        verdict = verify_with_verdict(
            signed_text=plain_text,
            signature=sig,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id="p-nodiff-001",
        )
        assert verdict == Verdict.UNKNOWN

    def test_happy_detail_version(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """detail 版：matched_* 字段全 None，fallback=NEITHER，sig_valid=True。"""
        plain_text = "ABCDE 无水印纯文本。"
        sig = _sign_payload(
            keypair,
            paragraph_id="p-neither-detail-001",
            signed_text=plain_text,
            agent_id="",
            prompt_hash="",
            created_at="",
        )
        detail = verify_with_verdict_detail(
            signed_text=plain_text,
            signature=sig,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id="p-neither-detail-001",
        )
        assert isinstance(detail, VerdictDetail)
        assert detail.verdict == Verdict.UNKNOWN
        assert detail.fallback_path == FallbackPath.NEITHER
        assert detail.signature_valid is True
        assert detail.zwc_extracted is False
        assert detail.paraphrase_extracted is False
        assert detail.matched_agent_id is None
        assert detail.matched_prompt_hash is None
        assert detail.zwc_bit_tampered is False

    def test_sad_signature_tampered(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """neither + 签名 1 位替换 → RED（sig_valid=False 短路）。"""
        plain_text = "无水印纯文本。"
        sig = _sign_payload(
            keypair,
            paragraph_id="p-neither-tamper-001",
            signed_text=plain_text,
            agent_id="",
            prompt_hash="",
            created_at="",
        )
        tampered = sig[:-1] + ("0" if sig[-1] != "0" else "1")

        verdict = verify_with_verdict(
            signed_text=plain_text,
            signature=tampered,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id="p-neither-tamper-001",
        )
        assert verdict == Verdict.RED

    def test_sad_invalid_hex_signature(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """neither + 非法 hex → RED。"""
        plain_text = "无水印纯文本。"
        verdict = verify_with_verdict(
            signed_text=plain_text,
            signature="not-hex-stuff-here",
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id="p-neither-badhex-001",
        )
        assert verdict == Verdict.RED

    def test_sad_signature_key_mismatch(
        self, registry: PromptRegistry, keypair: dict, other_keypair: dict
    ) -> None:
        """neither + pair_a 签 + pair_b 验 → RED。"""
        plain_text = "无水印纯文本。"
        sig = _sign_payload(
            keypair,
            paragraph_id="p-neither-keymismatch-001",
            signed_text=plain_text,
            agent_id="",
            prompt_hash="",
            created_at="",
        )

        verdict = verify_with_verdict(
            signed_text=plain_text,
            signature=sig,
            pub_key=other_keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id="p-neither-keymismatch-001",
        )
        assert verdict == Verdict.RED

    def test_sad_allow_list_mismatch(
        self, registry: PromptRegistry, keypair: dict
    ) -> None:
        """neither + allow_list 不匹配 → RED（短路）。"""
        plain_text = "无水印纯文本。"
        sig = _sign_payload(
            keypair,
            paragraph_id="p-neither-allowlist-001",
            signed_text=plain_text,
            agent_id="",
            prompt_hash="",
            created_at="",
        )

        verdict = verify_with_verdict(
            signed_text=plain_text,
            signature=sig,
            pub_key=keypair["public_path"],
            registry=registry,
            known_diffs=None,
            paragraph_id="p-neither-allowlist-001",
            allowed_pub_fingerprints={"f00dcafe" * 8},
        )
        assert verdict == Verdict.RED

    def test_sad_pubkey_missing(
        self, registry: PromptRegistry, keypair: dict, tmp_path: Path
    ) -> None:
        """neither + pubkey 文件不存在 → RED（pubkey_unreadable 短路）。"""
        plain_text = "无水印纯文本。"
        sig = _sign_payload(
            keypair,
            paragraph_id="p-neither-nokey-001",
            signed_text=plain_text,
            agent_id="",
            prompt_hash="",
            created_at="",
        )

        verdict = verify_with_verdict(
            signed_text=plain_text,
            signature=sig,
            pub_key=tmp_path / "no_pubkey_neither.pem",
            registry=registry,
            known_diffs=None,
            paragraph_id="p-neither-nokey-001",
        )
        assert verdict == Verdict.RED


# ===========================================================================
# TestDetectZwcBitTamper — 独立篡改检测单元（5 条 bonus 测试）
# ===========================================================================


class TestDetectZwcBitTamper:
    """``_detect_zwc_bit_tamper(signed_text, expected_payload_hex) → bool`` 单元测试。

    边界：
    * signed_text 非 str / None → True
    * expected_payload_hex 非 str / 长度 < 32 / 非 hex → True
    * 文本不含 zwc → True（保守：无法验证视为可疑）
    * zwc 解码抛 ZwcError → True
    * decoded payload 不足 16 字节 → True
    * 16 字节一致 → False
    * 16 字节任一不一致 → True
    """

    def test_match_returns_false(self) -> None:
        """zwc payload 与 expected 完全一致 → False。"""
        from emr_ai_watermark.embed import build_payload_bytes
        from emr_ai_watermark.zwc import encode_payload_to_zwc

        meta = _make_meta()
        payload = build_payload_bytes(ParagraphMeta(**{**meta.__dict__}))
        signed_text = encode_payload_to_zwc(payload, "可见文本 ABC。")
        expected_hex = payload.hex()
        assert _detect_zwc_bit_tamper(signed_text, expected_hex) is False

    def test_one_byte_diff_returns_true(self) -> None:
        """zwc payload 第 1 字节翻转 → True。"""
        from emr_ai_watermark.embed import build_payload_bytes
        from emr_ai_watermark.zwc import encode_payload_to_zwc

        meta = _make_meta()
        payload = build_payload_bytes(ParagraphMeta(**{**meta.__dict__}))
        signed_text = encode_payload_to_zwc(payload, "可见文本 ABC。")
        # 翻转 expected 第 1 字节
        flipped = bytearray(payload)
        flipped[0] ^= 0xFF
        expected_hex = bytes(flipped).hex()
        assert _detect_zwc_bit_tamper(signed_text, expected_hex) is True

    def test_no_zwc_in_text_returns_true(self) -> None:
        """文本不含 zwc → True（保守）。"""
        plain = "无水印文本"
        # 即便 expected 是合法的 hex
        assert _detect_zwc_bit_tamper(plain, "00" * 16) is True

    def test_invalid_hex_returns_true(self) -> None:
        """expected_payload_hex 非 hex → True。"""
        plain = "无水印文本"
        assert _detect_zwc_bit_tamper(plain, "not-a-hex") is True
        assert _detect_zwc_bit_tamper(plain, "ZZ" * 16) is True

    def test_short_hex_returns_true(self) -> None:
        """expected_payload_hex 长度 < 32 → True。"""
        plain = "无水印文本"
        assert _detect_zwc_bit_tamper(plain, "abcd") is True
        assert _detect_zwc_bit_tamper(plain, "") is True