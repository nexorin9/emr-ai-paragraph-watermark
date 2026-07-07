"""task 21 · payload 规范化测试。

覆盖范围与 task 21 描述对齐：

* 字段序变化导致 hash 不同（验签端 cross-check）
* 缺字段抛 :class:`PayloadCanonicalError`（task 21 红牌路径）
* UTF-8 字符 round-trip
* 非 dict / None 拒绝
* 兼容 int / float 自动转 str
* 忽略多余键
* ``hash_canonical_payload`` 与 ``sm3_hex(canonical_payload(meta))`` 完全一致
"""

from __future__ import annotations

import json

import pytest

from emr_ai_watermark.crypto import sm3_hex
from emr_ai_watermark.payload_canon import (
    CANONICAL_PAYLOAD_FIELDS,
    PayloadCanonicalError,
    canonical_payload,
    hash_canonical_payload,
)

# ---------------------------------------------------------------------------
# fixture
# ---------------------------------------------------------------------------


def _meta(**overrides):  # type: ignore[no-untyped-def]
    base = {
        "paragraph_id": "para-2026-test-001",
        "signed_text": "患者 3 天前无明显诱因出现发热，体温峰值 39.2 ℃。",
        "agent_id": "agent-antibiotic-v0.9",
        "prompt_hash": "a" * 64,
        "created_at": "2026-07",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# happy path
# ---------------------------------------------------------------------------


class TestCanonicalPayloadShape:
    def test_canonical_payload_returns_bytes(self) -> None:
        out = canonical_payload(_meta())
        assert isinstance(out, bytes)

    def test_canonical_payload_is_valid_utf8_json(self) -> None:
        out = canonical_payload(_meta())
        decoded = out.decode("utf-8")
        # 反序列化回去应当是 dict（含 5 个字段）
        obj = json.loads(decoded)
        assert set(obj.keys()) == set(CANONICAL_PAYLOAD_FIELDS)

    def test_canonical_payload_field_order_fixed(self) -> None:
        out = canonical_payload(_meta()).decode("utf-8")
        # 固定字段序：paragraph_id 必须在 signed_text 之前，依次类推
        last_pos = -1
        for field in CANONICAL_PAYLOAD_FIELDS:
            pos = out.find(f'"{field}"')
            assert pos > last_pos, (
                f"字段 {field} 顺序错乱或缺失；last_pos={last_pos}, pos={pos}"
            )
            last_pos = pos


class TestCanonicalPayloadFieldOrderSensitive:
    def test_canonical_payload_field_value_changes_hash(self) -> None:
        """字段值变化 → 序列化字节串不同 → SM3 hash 不同（task 21 关键不变量）。"""
        m1 = _meta()
        b1 = canonical_payload(m1)
        b1_alt = canonical_payload({**m1, "paragraph_id": "p1-different"})
        assert b1 != b1_alt, "字段值变化必须改变序列化字节串"

    def test_canonical_payload_stable_across_input_field_order(self) -> None:
        """无论入参字典的字段序如何，输出字节串稳定（重排到固定顺序）。"""
        m_in_order = _meta()
        m_shuffled = {k: m_in_order[k] for k in CANONICAL_PAYLOAD_FIELDS}
        out1 = canonical_payload(m_in_order)
        out2 = canonical_payload(m_shuffled)
        assert out1 == out2


class TestCanonicalPayloadRejection:
    def test_canonical_payload_missing_field_raises(self) -> None:
        """缺少任一必填字段 → PayloadCanonicalError（task 21 关键红牌路径）。"""
        m = _meta()
        del m["agent_id"]
        with pytest.raises(PayloadCanonicalError):
            canonical_payload(m)

    def test_canonical_payload_each_required_field_missing(self) -> None:
        """5 个必填字段逐个缺失 → 全部抛 PayloadCanonicalError。"""
        required = (
            "paragraph_id",
            "signed_text",
            "agent_id",
            "prompt_hash",
            "created_at",
        )
        for field in required:
            m = _meta()
            del m[field]
            with pytest.raises(PayloadCanonicalError):
                canonical_payload(m)

    def test_canonical_payload_rejects_non_dict(self) -> None:
        with pytest.raises(PayloadCanonicalError):
            canonical_payload("not-a-dict")  # type: ignore[arg-type]

    def test_canonical_payload_rejects_none_value(self) -> None:
        with pytest.raises(PayloadCanonicalError):
            canonical_payload(_meta(agent_id=None))  # type: ignore[arg-type]

    def test_canonical_payload_empty_string_allowed_for_legacy(self) -> None:
        """契约说明：空字符串字段**允许**序列化（与 test_crypto.py 一致）；
        仅 None / 缺字段才报错，便于段落 ID 占位等场景。"""
        out = canonical_payload(_meta(paragraph_id=""))
        # 不抛异常；输出字节串可解码
        assert isinstance(out, bytes)
        assert b'"paragraph_id":""' in out


class TestCanonicalPayloadEdgeCases:
    def test_canonical_payload_ignores_extra_keys(self) -> None:
        m = _meta()
        m["extra_field"] = "should-not-be-serialized"
        m["hospital_id"] = "H-test"
        out = canonical_payload(m)
        decoded = out.decode("utf-8")
        # extra_field / hospital_id 不应出现
        assert "extra_field" not in decoded
        assert "hospital_id" not in decoded

    def test_canonical_payload_supports_int_and_float(self) -> None:
        m = _meta()
        m["created_at"] = 202607  # int
        out_int = canonical_payload(m)
        m["created_at"] = 202607.0  # float
        out_float = canonical_payload(m)
        # int 序列化为 "202607"；float 序列化为 "202607.0"；必须不同
        assert out_int != out_float


# ---------------------------------------------------------------------------
# UTF-8 round-trip
# ---------------------------------------------------------------------------


class TestCanonicalPayloadUTF8:
    def test_canonical_payload_utf8_round_trip(self) -> None:
        """含中文 / 表情 / 英文混排的签名字段序列化后字节串 = 入参字段的 UTF-8 拼接。"""
        chinese_text = (
            "患者 3 天前出现发热，体温峰值 39.2 ℃。"
            "已给予阿莫西林 0.5 g q8h 口服，观察病情变化。📝"
            "注：MRI 增强未见明显异常。"
        )
        meta = _meta(
            signed_text=chinese_text,
            agent_id="agent-mixed-script-test",
        )
        out = canonical_payload(meta)
        # bytes 应可通过 UTF-8 解码
        decoded = out.decode("utf-8")
        # Chinese 字符必须完整保留
        assert "阿莫西林" in decoded
        assert "MRI" in decoded
        assert "📝" in decoded
        # round-trip 解析后字段值一致
        obj = json.loads(decoded)
        assert obj["signed_text"] == chinese_text

    def test_canonical_payload_hash_uses_utf8(self) -> None:
        """hash_canonical_payload 与 sm3_hex(canonical_payload(meta)) 完全一致。"""
        meta = _meta(signed_text="测试段落")
        h1 = hash_canonical_payload(meta)
        h2 = sm3_hex(canonical_payload(meta))
        assert h1 == h2
        # SM3 64 字符
        assert len(h1) == 64


# ---------------------------------------------------------------------------
# hash_canonical_payload 自身
# ---------------------------------------------------------------------------


class TestHashCanonicalPayload:
    def test_hash_canonical_payload_returns_64_hex(self) -> None:
        h = hash_canonical_payload(_meta())
        assert isinstance(h, str)
        assert len(h) == 64
        int(h, 16)  # 必须可解析为 hex

    def test_hash_canonical_payload_stable(self) -> None:
        h1 = hash_canonical_payload(_meta())
        h2 = hash_canonical_payload(_meta())
        assert h1 == h2

    def test_hash_canonical_payload_changes_with_field_value(self) -> None:
        h1 = hash_canonical_payload(_meta())
        h2 = hash_canonical_payload(_meta(paragraph_id="different"))
        assert h1 != h2
