"""tests/test_zwc_decode.py — 零宽字符解码器（zwc_decode.py）单元测试。

覆盖范围（与 task 17 steps 对齐）：
    1. round-trip：encode → decode_payload_from_zwc 在多档 payload 大小下一致
    2. 边界：1 ZWC char / 12 bits / 200 bits（25 字节）三档容量边界用例
    3. 异常：空文本 / 空 payload / 超长 payload（> 200 bits）→ 抛对应异常
    4. 污染剥离：含已存在零宽字符 + 可见字符的文本 → 解码不崩溃 + 仅解零宽段
    5. WARN 提示：含可见字符污染时记录 WARN 日志
    6. 工具函数：_strip_existing_zwc / _validate_zwc_stream 单测
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from emr_ai_watermark.zwc import (  # noqa: E402
    MAX_PAYLOAD_BITS,
    ZwcCapacityError,
    ZwcEmptyError,
    ZwcError,
    _BIT_TO_CHAR,
    _split_payload_to_bits,
    encode_payload_to_zwc,
)
from emr_ai_watermark.zwc_decode import (  # noqa: E402
    _strip_existing_zwc,
    _validate_zwc_stream,
    decode_payload_from_zwc,
)


# ---------------------------------------------------------------------------
# 测试 fixture & helper
# ---------------------------------------------------------------------------


SAMPLE_TEXT = (
    "患者于入院第3天出现低热，体温波动在37.4–37.8℃之间，"
    "咳嗽较前加重，咳少量白黏痰，无明显胸痛及呼吸困难。"
    "查体：双肺呼吸音粗，未闻及明显干湿啰音。"
)


def _build_zwc_stream(bits: str) -> str:
    """Helper: 手工构造零宽字符流（用于绕过 encoder 直接构造边界用例）。"""
    if len(bits) % 2 != 0:
        raise ValueError("bits 必须为偶数长度")
    out: list[str] = []
    for i in range(0, len(bits), 2):
        idx = (bits[i] == "1") * 2 + (bits[i + 1] == "1")
        out.append(_BIT_TO_CHAR[idx])
    return "".join(out)


# ---------------------------------------------------------------------------
# decode_payload_from_zwc 主路径
# ---------------------------------------------------------------------------


class TestDecodePayloadFromZwc:
    """decode_payload_from_zwc 主解码路径。"""

    def test_returns_hex_string(self) -> None:
        """返回类型为 hex str（非 bytes）。"""
        payload = b"\x01\x02\x03"
        text = encode_payload_to_zwc(payload, "段落")
        out = decode_payload_from_zwc(text)
        assert isinstance(out, str)
        assert out == "010203"

    def test_200bit_roundtrip(self) -> None:
        """200 bits（25 字节 = 100 ZWC chars）round-trip 一致。"""
        payload = bytes(range(25))  # 0x00..0x18
        text = encode_payload_to_zwc(payload, "病程段落内容")
        assert decode_payload_from_zwc(text) == payload.hex()

    def test_12bit_truncates_to_8bit(self) -> None:
        """12 bits（6 ZWC chars）→ 截断到 8 bits（1 byte）。"""
        # 12 bits = 010101010101；前 8 bits = 01010101 = 0x55 = 85
        stream = _build_zwc_stream("010101010101")
        assert decode_payload_from_zwc(stream) == "55"

    def test_1_zwc_char_truncation_raises(self) -> None:
        """1 ZWC char（2 bits）→ 截断到 0 → ZwcError。"""
        stream = _BIT_TO_CHAR[0]  # 1 ZWC char
        with pytest.raises(ZwcError):
            decode_payload_from_zwc(stream)

    def test_3_zwc_chars_truncation_raises(self) -> None:
        """3 ZWC chars（6 bits）→ 截断到 0 → ZwcError。"""
        stream = _BIT_TO_CHAR[0] * 3  # 3 chars = 6 bits
        with pytest.raises(ZwcError):
            decode_payload_from_zwc(stream)

    def test_empty_text_raises(self) -> None:
        """纯可见文本（无 ZWC）→ ZwcEmptyError。"""
        with pytest.raises(ZwcEmptyError):
            decode_payload_from_zwc("纯可见文本无零宽")

    def test_empty_string_raises(self) -> None:
        """空字符串 → ZwcEmptyError。"""
        with pytest.raises(ZwcEmptyError):
            decode_payload_from_zwc("")

    def test_capacity_exceeded_raises(self) -> None:
        """101 ZWC chars = 202 bits > 200 → ZwcCapacityError。"""
        stream = _BIT_TO_CHAR[0] * 101
        with pytest.raises(ZwcCapacityError):
            decode_payload_from_zwc(stream)

    def test_exact_max_capacity_succeeds(self) -> None:
        """100 ZWC chars = 200 bits = MAX_PAYLOAD_BITS → 正常解码（25 字节）。"""
        stream = _BIT_TO_CHAR[0] * 100
        out_hex = decode_payload_from_zwc(stream)
        # 25 bytes → 50 hex chars；payload 全 0x00 → 50 个 "0"
        assert out_hex == "0" * 50

    def test_visible_text_ignored(self) -> None:
        """纯可见文本 + ZWC 段 → 仅解码 ZWC 段。"""
        payload = b"test"
        text = encode_payload_to_zwc(payload, "病程段落内容")
        out_hex = decode_payload_from_zwc(text)
        assert out_hex == payload.hex()

    def test_visible_pollution_warns_but_succeeds(self, caplog) -> None:
        """含可见污染 → WARN 日志 + 仍能解码 ZWC 段。"""
        payload = b"abcde"
        stream = _build_zwc_stream(_split_payload_to_bits(payload))
        polluted = "段落内容" + stream
        with caplog.at_level("WARNING", logger="emr_ai_watermark.zwc_decode"):
            out_hex = decode_payload_from_zwc(polluted)
        assert out_hex == payload.hex()
        assert any("可见" in rec.message for rec in caplog.records)

    def test_visible_pollution_disabled_silent(self, caplog) -> None:
        """warn_on_pollution=False → 即使有污染也不 WARN。"""
        payload = b"xy"
        stream = _build_zwc_stream(_split_payload_to_bits(payload))
        polluted = "段落" + stream
        with caplog.at_level("WARNING", logger="emr_ai_watermark.zwc_decode"):
            out_hex = decode_payload_from_zwc(polluted, warn_on_pollution=False)
        assert out_hex == payload.hex()
        assert not any("可见" in rec.message for rec in caplog.records)

    def test_no_warn_when_pure_zwc(self, caplog) -> None:
        """纯 ZWC 流（无可见字符）→ 不 WARN。"""
        payload = b"xy"
        stream = _build_zwc_stream(_split_payload_to_bits(payload))
        with caplog.at_level("WARNING", logger="emr_ai_watermark.zwc_decode"):
            out_hex = decode_payload_from_zwc(stream)
        assert out_hex == payload.hex()
        assert not any("可见" in rec.message for rec in caplog.records)

    def test_non_string_raises_type_error(self) -> None:
        """非字符串输入 → TypeError。"""
        with pytest.raises(TypeError):
            decode_payload_from_zwc(b"bytes input")  # type: ignore[arg-type]

    def test_non_string_int_raises_type_error(self) -> None:
        """整数输入 → TypeError。"""
        with pytest.raises(TypeError):
            decode_payload_from_zwc(12345)  # type: ignore[arg-type]

    def test_handles_preexisting_zwc_without_crash(self) -> None:
        """含 pre-existing ZWC 污染的文本 → 解码不崩溃（payload 会被污染破坏但不抛异常）。"""
        payload = b"test"
        pure_stream = _build_zwc_stream(_split_payload_to_bits(payload))
        # 注入额外 ZWC 字符模拟污染
        pollution = _BIT_TO_CHAR[1] + _BIT_TO_CHAR[2]
        polluted = "段落" + pollution + pure_stream
        # 解码会收集所有 ZWC 字符（污染 + 真实 payload），payload 会被破坏但不应崩溃
        out_hex = decode_payload_from_zwc(polluted)
        assert isinstance(out_hex, str)
        # 此时 payload 已被污染破坏，不等于原始 "test"
        assert out_hex != payload.hex()

    def test_unicode_visible_text(self) -> None:
        """含中文 + emoji 占位 + ZWC → 正确解码。"""
        payload = b"uvw"
        stream = _build_zwc_stream(_split_payload_to_bits(payload))
        polluted = "病程内容📋 段落：" + stream
        out_hex = decode_payload_from_zwc(polluted)
        assert out_hex == payload.hex()

    def test_sm3_12byte_payload_roundtrip(self) -> None:
        """SM3 hex 前 12 字节（96 bits）round-trip（spec.md §4.1 最小可用示例）。"""
        sm3_hex = "a1b2c3d4e5f6789012345678"  # 24 hex chars = 12 bytes
        payload = bytes.fromhex(sm3_hex)
        text = encode_payload_to_zwc(payload, SAMPLE_TEXT)
        out_hex = decode_payload_from_zwc(text)
        assert out_hex == sm3_hex
        # bytes.fromhex 双向一致
        assert bytes.fromhex(out_hex) == payload

    @pytest.mark.parametrize("size", [1, 2, 5, 8, 12, 16, 20, 25])
    def test_roundtrip_various_payload_sizes(self, size: int) -> None:
        """多种 payload 大小（1–25 字节）的 encode → decode round-trip。"""
        payload = bytes((i * 7 + 3) % 256 for i in range(size))
        text = encode_payload_to_zwc(payload, "段落内容")
        assert decode_payload_from_zwc(text) == payload.hex()


# ---------------------------------------------------------------------------
# _strip_existing_zwc 工具函数
# ---------------------------------------------------------------------------


class TestStripExistingZwc:
    """_strip_existing_zwc 工具函数。"""

    def test_strips_all_four_zwc(self) -> None:
        """剥离全部四种 ZWC（U+200B / U+200C / U+200D / U+FEFF）。"""
        text = (
            "a" + _BIT_TO_CHAR[0] + "b" + _BIT_TO_CHAR[1]
            + "c" + _BIT_TO_CHAR[2] + "d" + _BIT_TO_CHAR[3]
        )
        assert _strip_existing_zwc(text) == "abcd"

    def test_no_change_when_no_zwc(self) -> None:
        """无 ZWC 时不变。"""
        text = "纯文本无零宽字符"
        assert _strip_existing_zwc(text) == text

    def test_empty_string(self) -> None:
        """空字符串返回空字符串。"""
        assert _strip_existing_zwc("") == ""

    def test_unicode_preserved(self) -> None:
        """中文 / emoji 等保留。"""
        text = "病程📋" + _BIT_TO_CHAR[0] + "内容"
        assert _strip_existing_zwc(text) == "病程📋内容"

    def test_only_zwc(self) -> None:
        """纯 ZWC 字符串剥离后为空。"""
        text = _BIT_TO_CHAR[0] + _BIT_TO_CHAR[3]
        assert _strip_existing_zwc(text) == ""

    def test_realistic_dirty_text(self) -> None:
        """真实风格污染文本：连续 ZWC 串 + 可见字符混排。"""
        text = (
            "段落开始"
            + _BIT_TO_CHAR[0] + _BIT_TO_CHAR[1] + _BIT_TO_CHAR[2]
            + "中段内容"
            + _BIT_TO_CHAR[3]
            + "段落结尾"
        )
        assert _strip_existing_zwc(text) == "段落开始中段内容段落结尾"


# ---------------------------------------------------------------------------
# _validate_zwc_stream 工具函数
# ---------------------------------------------------------------------------


class TestValidateZwcStream:
    """_validate_zwc_stream 工具函数。"""

    def test_returns_bits_list(self) -> None:
        """返回 list[int] bits。"""
        # idx=0 (00), idx=3 (11) → bits [0,0,1,1]
        stream = _BIT_TO_CHAR[0] + _BIT_TO_CHAR[3]
        assert _validate_zwc_stream(stream) == [0, 0, 1, 1]

    def test_full_byte(self) -> None:
        """4 ZWC chars = 8 bits = 1 byte。"""
        # 00 01 10 11 → [0,0,0,1,1,0,1,1]
        stream = "".join(_BIT_TO_CHAR)
        assert _validate_zwc_stream(stream) == [0, 0, 0, 1, 1, 0, 1, 1]

    def test_empty_raises(self) -> None:
        """空流 → ZwcEmptyError。"""
        with pytest.raises(ZwcEmptyError):
            _validate_zwc_stream("")

    def test_visible_char_raises(self) -> None:
        """含可见字符 → ZwcError。"""
        with pytest.raises(ZwcError):
            _validate_zwc_stream("a" + _BIT_TO_CHAR[0])

    def test_emoji_raises(self) -> None:
        """含 emoji → ZwcError。"""
        with pytest.raises(ZwcError):
            _validate_zwc_stream(_BIT_TO_CHAR[0] + "📋" + _BIT_TO_CHAR[3])

    def test_capacity_exceeded(self) -> None:
        """101 ZWC chars = 202 bits > 200 → ZwcCapacityError。"""
        stream = _BIT_TO_CHAR[0] * 101
        with pytest.raises(ZwcCapacityError):
            _validate_zwc_stream(stream)

    def test_exact_max_capacity(self) -> None:
        """100 ZWC chars = 200 bits = MAX_PAYLOAD_BITS → 不抛异常。"""
        stream = _BIT_TO_CHAR[0] * 100
        bits = _validate_zwc_stream(stream)
        assert len(bits) == 200
        assert all(b == 0 for b in bits)  # 全 0 字符

    def test_all_four_zwc_chars_round_trip(self) -> None:
        """四种 ZWC 字符循环 → bits 模式正确。"""
        stream = "".join(_BIT_TO_CHAR)
        bits = _validate_zwc_stream(stream)
        # idx 0→00, 1→01, 2→10, 3→11
        assert bits == [0, 0, 0, 1, 1, 0, 1, 1]

    def test_max_payload_bits_constant(self) -> None:
        """MAX_PAYLOAD_BITS == 200（与 spec.md §5 MVP 基线对齐）。"""
        assert MAX_PAYLOAD_BITS == 200


# ---------------------------------------------------------------------------
# 集成测试
# ---------------------------------------------------------------------------


class TestIntegration:
    """与 zwc.py 编码器及 spec.md §4 数据契约的集成验证。"""

    def test_strip_then_encode_then_decode(self) -> None:
        """_strip_existing_zwc → encode → decode 等价于直接 encode。"""
        # 模拟嵌入前的污染剥离（spec.md §4.4 降级路径前序步骤）
        polluted_source = "段落" + _BIT_TO_CHAR[1] + "内容" + _BIT_TO_CHAR[2]
        stripped = _strip_existing_zwc(polluted_source)
        assert stripped == "段落内容"

        payload = b"abc"
        text = encode_payload_to_zwc(payload, stripped)
        out_hex = decode_payload_from_zwc(text)
        assert out_hex == payload.hex()

    def test_sm3_prompt_hash_12byte_minimal_example(self) -> None:
        """最小可用示例：SM3 hex 前 12 字节 round-trip（spec.md §4.1）。"""
        # 模拟 SM3(prompt_hash) 取前 12 字节
        sm3_first_12 = b"\xa1\xb2\xc3\xd4\xe5\xf6\x78\x90\x12\x34\x56\x78"
        text = encode_payload_to_zwc(sm3_first_12, SAMPLE_TEXT)
        out_hex = decode_payload_from_zwc(text)
        assert bytes.fromhex(out_hex) == sm3_first_12

    def test_extract_zwc_only_to_hex_for_audit_log(self) -> None:
        """解码器返回 hex 便于嵌入审计日志 / JSON 序列化。"""
        payload = b"\xde\xad\xbe\xef"
        text = encode_payload_to_zwc(payload, SAMPLE_TEXT)
        out_hex = decode_payload_from_zwc(text)
        # hex 字符串可直接序列化
        import json

        audit_record = {"paragraph_id": "para-0001", "extracted_hex": out_hex}
        serialized = json.dumps(audit_record, ensure_ascii=False)
        assert "deadbeef" in serialized


if __name__ == "__main__":
    pytest.main([__file__, "-v"])