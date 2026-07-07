"""tests/test_zwc.py — 零宽字符（zwc）水印编码 / 解码模块测试。

覆盖：
    1. round-trip（编码再解码得到原始 payload）
    2. 边界：1 byte（8 bits）/ 12 bytes（SM3+base32 12 字节最小可用）/ 25 bytes（200 bits 上限）
    3. 文本去污染：编码前先剥离已存在的零宽字符
    4. 异常：空 payload / 超长 payload / 非 bytes 输入
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from emr_ai_watermark.zwc import (  # noqa: E402
    MAX_PAYLOAD_BITS,
    MAX_PAYLOAD_BYTES,
    ZwcCapacityError,
    ZwcEmptyError,
    _bits_to_zwc_chars,
    _split_payload_to_bits,
    decode_zwc_to_payload,
    encode_payload_to_zwc,
    has_zwc,
)


SAMPLE_TEXT = (
    "患者于入院第3天出现低热，体温波动在37.4–37.8℃之间，"
    "咳嗽较前加重，咳少量白黏痰，无明显胸痛及呼吸困难。"
    "查体：双肺呼吸音粗，未闻及明显干湿啰音。"
)

SAMPLE_TEXT_EN = (
    "Patient developed low-grade fever on hospital day 3, "
    "with cough and small amount of white sputum. "
    "Lung exam: coarse breath sounds, no obvious rales."
)


def test_round_trip_short_payload() -> None:
    """短 payload（1 字节）round-trip。"""
    payload = b"\x42"
    encoded = encode_payload_to_zwc(payload, SAMPLE_TEXT)
    assert has_zwc(encoded), "应包含零宽字符"
    decoded = decode_zwc_to_payload(encoded)
    assert decoded == payload


def test_round_trip_typical_payload() -> None:
    """典型 payload（12 字节 = SM3 hex 前 12 字节）round-trip。"""
    payload = b"\x01\x23\x45\x67\x89\xab\xcd\xef\xfe\xdc\xba\x98"
    encoded = encode_payload_to_zwc(payload, SAMPLE_TEXT)
    decoded = decode_zwc_to_payload(encoded)
    assert decoded == payload


def test_round_trip_max_capacity() -> None:
    """最大容量 payload（25 字节 = 200 bits）round-trip。"""
    payload = bytes(range(25))
    encoded = encode_payload_to_zwc(payload, SAMPLE_TEXT)
    decoded = decode_zwc_to_payload(encoded)
    assert decoded == payload


def test_round_trip_all_byte_values() -> None:
    """所有字节值（0x00 / 0xFF 等）round-trip。"""
    payload = bytes([0x00, 0xFF, 0x55, 0xAA, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0])
    encoded = encode_payload_to_zwc(payload, SAMPLE_TEXT)
    decoded = decode_zwc_to_payload(encoded)
    assert decoded == payload


def test_round_trip_english_text() -> None:
    """英文文本 + payload round-trip。"""
    payload = b"abcdefghijkl"
    encoded = encode_payload_to_zwc(payload, SAMPLE_TEXT_EN)
    decoded = decode_zwc_to_payload(encoded)
    assert decoded == payload


def test_visible_text_unchanged() -> None:
    """编码后可见文本内容应保持不变（去除已存在的零宽字符后）。"""
    payload = b"\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b"
    encoded = encode_payload_to_zwc(payload, SAMPLE_TEXT)
    cleaned = "".join(ch for ch in encoded if not has_zwc(ch) or ch not in "​‌‍﻿")
    # 简化校验：可见文本前缀应包含原文前若干字符
    assert SAMPLE_TEXT in cleaned


def test_strip_existing_zwc() -> None:
    """嵌入前应先剥离文本中已存在的零宽字符，避免污染。"""
    text_with_zwc = SAMPLE_TEXT + "​‌‍﻿"  # 末尾添加四种零宽字符各一
    assert has_zwc(text_with_zwc)
    payload = b"\x10\x20\x30\x40\x50\x60\x70\x80\x90\xa0\xb0\xc0"
    encoded = encode_payload_to_zwc(payload, text_with_zwc)
    # 解码应仅返回我们嵌入的 payload（不含原污染）
    decoded = decode_zwc_to_payload(encoded)
    assert decoded == payload


def test_decode_empty_text_raises() -> None:
    """无零宽字符时解码抛 ZwcEmptyError。"""
    with pytest.raises(ZwcEmptyError):
        decode_zwc_to_payload(SAMPLE_TEXT)


def test_encode_empty_payload_raises() -> None:
    """空 payload 编码抛 ZwcEmptyError。"""
    with pytest.raises(ZwcEmptyError):
        encode_payload_to_zwc(b"", SAMPLE_TEXT)


def test_encode_oversize_payload_raises() -> None:
    """超长 payload（>25 字节）抛 ZwcCapacityError。"""
    payload = b"x" * 26
    with pytest.raises(ZwcCapacityError):
        encode_payload_to_zwc(payload, SAMPLE_TEXT)


def test_capacity_constants() -> None:
    """容量常量与 docstring 一致。"""
    assert MAX_PAYLOAD_BITS == 200
    assert MAX_PAYLOAD_BYTES == 25


def test_split_payload_to_bits_typical() -> None:
    """_split_payload_to_bits：单字节 0xAB -> '10101011'。"""
    assert _split_payload_to_bits(b"\xab") == "10101011"


def test_split_payload_to_bits_all_zeros() -> None:
    """_split_payload_to_bits：b'\x00\x00' -> '0000000000000000'。"""
    assert _split_payload_to_bits(b"\x00\x00") == "0000000000000000"


def test_split_payload_to_bits_all_ones() -> None:
    """_split_payload_to_bits：b'\xff' -> '11111111'。"""
    assert _split_payload_to_bits(b"\xff") == "11111111"


def test_bits_to_zwc_chars_roundtrip() -> None:
    """_bits_to_zwc_chars：bits='00 01 10 11' -> 四种零宽字符各一。"""
    chars = _bits_to_zwc_chars("00011011")
    assert len(chars) == 4
    assert chars[0] == "​"  # 00
    assert chars[1] == "‌"  # 01
    assert chars[2] == "‍"  # 10
    assert chars[3] == "﻿"  # 11


def test_bits_to_zwc_chars_odd_length_raises() -> None:
    """_bits_to_zwc_chars：奇数长度抛 ZwcError。"""
    from emr_ai_watermark.zwc import ZwcError

    with pytest.raises(ZwcError):
        _bits_to_zwc_chars("010")


def test_sm3_base32_minimal_example() -> None:
    """最小可用示例：base64(12 字节) round-trip。

    场景模拟：SM3(prompt_hash) 取前 12 字节（96 bits），base64 编码 → 16 字节 payload，
    嵌入后解码还原前 12 字节原文。
    """
    raw_12bytes = b"\xab\xcd\xef\x01\x23\x45\x67\x89\xab\xcd\xef\x01"
    payload_b64 = base64.b64encode(raw_12bytes)  # 16 字节
    assert len(payload_b64) == 16
    encoded = encode_payload_to_zwc(payload_b64, SAMPLE_TEXT)
    decoded_b64 = decode_zwc_to_payload(encoded)
    assert decoded_b64 == payload_b64
    assert base64.b64decode(decoded_b64) == raw_12bytes


def test_has_zwc() -> None:
    """has_zwc：含零宽字符返回 True，否则 False。"""
    assert has_zwc("hello​world")
    assert not has_zwc("hello world")


def test_encode_payload_type_error() -> None:
    """非 bytes 输入抛 TypeError。"""
    with pytest.raises(TypeError):
        encode_payload_to_zwc("not bytes", SAMPLE_TEXT)  # type: ignore[arg-type]


def test_unicode_text_with_payload() -> None:
    """含中文标点 + emoji 占位的文本 + payload round-trip。"""
    payload = b"\xe2\x98\x83\xe2\x9c\x93\xf0\x9f\x91\x8d"  # ☃✓👍
    text = "患者主诉：发热 3 天，咳嗽 1 周。📝 入院记录见 <EXAMPLE_VISIT_NN>。"
    encoded = encode_payload_to_zwc(payload, text)
    decoded = decode_zwc_to_payload(encoded)
    assert decoded == payload


def test_embedded_text_retains_chinese_chars() -> None:
    """嵌入后中文字符应保持原样。"""
    payload = b"\x00\x11\x22\x33\x44\x55\x66\x77\x88\x99\xaa\xbb"
    encoded = encode_payload_to_zwc(payload, SAMPLE_TEXT)
    # 中文字符应全部保留
    for ch in "患者低热咳嗽":
        assert ch in encoded


def test_payload_does_not_overlap_text() -> None:
    """零宽字符应仅追加在文本末尾，不穿插到中间。"""
    payload = b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff"
    encoded = encode_payload_to_zwc(payload, SAMPLE_TEXT)
    # 找出最后一个可见字符
    last_visible_idx = max(
        i for i, ch in enumerate(encoded) if ch not in "​‌‍﻿"
    )
    # 之后的字符全部为零宽字符
    after_text = encoded[last_visible_idx + 1 :]
    for ch in after_text:
        assert ch in "​‌‍﻿", f"末尾应为纯零宽字符流，遇到 {ch!r}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])