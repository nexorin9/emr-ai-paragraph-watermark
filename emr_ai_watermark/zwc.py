"""零宽字符（Zero-Width Character）水印编码 / 解码模块。

通道容量：2 bits / 字符，四种零宽字符 U+200B / U+200C / U+200D / U+FEFF
映射关系：
    00 -> U+200B (ZERO WIDTH SPACE)
    01 -> U+200C (ZERO WIDTH NON-JOINER)
    10 -> U+200D (ZERO WIDTH JOINER)
    11 -> U+FEFF (ZERO WIDTH NO-BREAK SPACE / BOM)

Payload 容量上限：200 bits（25 字节，等价于 SM3 hex 前 50 字符）。

设计要点：
    * 编码：将 payload bytes 拆为 bits，按 2 bits 一组映射到零宽字符。
    * 解码：扫描零宽字符流 → 还原 bits → 重组成 payload bytes。
    * 文本去污染：嵌入前先剥离文本中已存在的零宽字符，避免影响解码。
"""

from __future__ import annotations

from typing import Iterable

# 四种零宽字符映射（2 bits -> 字符）
_BIT_TO_CHAR: tuple[str, str, str, str] = ("​", "‌", "‍", "﻿")
_CHAR_TO_BIT: dict[str, int] = {ch: i for i, ch in enumerate(_BIT_TO_CHAR)}

_ZWC_CHARS: frozenset[str] = frozenset(_BIT_TO_CHAR)

# payload 容量上限：200 bits / 25 字节
MAX_PAYLOAD_BITS: int = 200
MAX_PAYLOAD_BYTES: int = MAX_PAYLOAD_BITS // 8


class ZwcError(Exception):
    """零宽字符水印模块通用异常基类。"""


class ZwcCapacityError(ZwcError):
    """Payload 长度超过 200 bits 上限。"""


class ZwcEmptyError(ZwcError):
    """Payload 为空（长度 0）。"""


class ZwcPollutionError(ZwcError):
    """文本中已存在零宽字符污染（编码后混入解码流）。"""


def _split_payload_to_bits(payload: bytes) -> str:
    """将 payload bytes 拆为 bits 字符串（'010110…'）。

    Args:
        payload: 待编码的字节序列，长度 1–25（即 8–200 bits）。

    Returns:
        由 '0' / '1' 组成的字符串；长度为 len(payload) * 8。
    """
    if not payload:
        raise ZwcEmptyError("payload 为空（0 字节）")
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ZwcCapacityError(
            f"payload 长度 {len(payload)} 字节超出上限 {MAX_PAYLOAD_BYTES} 字节（{MAX_PAYLOAD_BITS} bits）"
        )
    bits: list[str] = []
    for byte in payload:
        bits.append(format(byte, "08b"))
    return "".join(bits)


def _bits_to_zwc_chars(bits: str) -> str:
    """将 bits 字符串按 2 bits 一组映射为零宽字符。

    要求 bits 长度为偶数；非偶数时抛 ZwcError。
    """
    if len(bits) % 2 != 0:
        raise ZwcError(f"bits 长度必须为偶数，实际 {len(bits)}")
    out: list[str] = []
    for i in range(0, len(bits), 2):
        idx = (bits[i] == "1") * 2 + (bits[i + 1] == "1")
        out.append(_BIT_TO_CHAR[idx])
    return "".join(out)


def _strip_existing_zwc(text: str) -> str:
    """剥离文本中已存在的零宽字符。"""
    return "".join(ch for ch in text if ch not in _ZWC_CHARS)


def _validate_zwc_stream(stream: str) -> list[int]:
    """校验并解析零宽字符流为 bits 列表。

    Args:
        stream: 仅由四种零宽字符组成的字符串。

    Returns:
        bits 列表（每个元素 0/1）。

    Raises:
        ZwcError: 流为空 / 长度非偶数 / 包含非零宽字符。
    """
    if not stream:
        raise ZwcEmptyError("零宽字符流为空")
    bits: list[int] = []
    for ch in stream:
        if ch not in _CHAR_TO_BIT:
            raise ZwcError(f"流中包含非零宽字符：{ch!r}")
        bits.extend(((_CHAR_TO_BIT[ch] >> 1) & 1, _CHAR_TO_BIT[ch] & 1))
    if len(bits) > MAX_PAYLOAD_BITS:
        raise ZwcCapacityError(
            f"零宽流解析后 bits={len(bits)}，超出上限 {MAX_PAYLOAD_BITS}"
        )
    return bits


def _bits_to_payload(bits: Iterable[int]) -> bytes:
    """将 bits 序列重组为 payload bytes。

    要求 bits 长度为 8 的倍数。
    """
    bit_list = list(bits)
    if not bit_list:
        raise ZwcEmptyError("bits 为空")
    if len(bit_list) % 8 != 0:
        raise ZwcError(f"bits 长度必须为 8 的倍数，实际 {len(bit_list)}")
    if len(bit_list) > MAX_PAYLOAD_BITS:
        raise ZwcCapacityError(
            f"bits 长度 {len(bit_list)} 超出上限 {MAX_PAYLOAD_BITS}"
        )
    out = bytearray()
    for i in range(0, len(bit_list), 8):
        value = 0
        for j in range(8):
            value = (value << 1) | (bit_list[i + j] & 1)
        out.append(value)
    return bytes(out)


def encode_payload_to_zwc(payload: bytes, text: str) -> str:
    """将 payload 嵌入到文本尾部零宽字符流中。

    嵌入策略：在去污染的文本末尾追加零宽字符流（payload bits 的映射）。
    文本内容不变（零宽字符不可见），但长度增加。

    Args:
        payload: 待嵌入字节序列（1–25 字节）。
        text: 原始可见文本（可含已存在的零宽字符，将被剥离）。

    Returns:
        嵌入零宽字符流后的文本（= 去污染文本 + 零宽字符流）。
    """
    if not isinstance(payload, (bytes, bytearray)):
        raise TypeError(f"payload 必须为 bytes，实际 {type(payload).__name__}")
    payload = bytes(payload)
    if not payload:
        raise ZwcEmptyError("payload 为空（0 字节）")
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ZwcCapacityError(
            f"payload 长度 {len(payload)} 字节超出上限 {MAX_PAYLOAD_BYTES} 字节"
        )

    cleaned_text = _strip_existing_zwc(text)
    bits = _split_payload_to_bits(payload)
    zwc_stream = _bits_to_zwc_chars(bits)
    return cleaned_text + zwc_stream


def decode_zwc_to_payload(text: str) -> bytes:
    """从文本中提取尾部零宽字符流并还原 payload。

    提取策略：
        1. 扫描文本，收集所有零宽字符。
        2. 校验流（仅含四种零宽字符 + 长度 ≤ 200 bits + 偶数位）。
        3. 重组 payload bytes。

    Args:
        text: 含零宽字符流的文本。

    Returns:
        payload bytes。

    Raises:
        ZwcEmptyError: 文本中无零宽字符。
        ZwcCapacityError: 流长度超出 200 bits。
        ZwcError: bits 长度非 8 倍数。
    """
    stream_chars = [ch for ch in text if ch in _ZWC_CHARS]
    if not stream_chars:
        raise ZwcEmptyError("文本中无零宽字符")
    stream = "".join(stream_chars)
    bits = _validate_zwc_stream(stream)
    if len(bits) % 8 != 0:
        # 偶数位但非 8 倍数：截断到最近的 8 倍数（保守策略，丢弃尾部）
        truncated = (len(bits) // 8) * 8
        if truncated == 0:
            raise ZwcError(
                f"bits 长度 {len(bits)} 非 8 倍数且截断后为 0，无法还原 payload"
            )
        bits = bits[:truncated]
    return _bits_to_payload(bits)


def has_zwc(text: str) -> bool:
    """判断文本中是否包含零宽字符。"""
    return any(ch in _ZWC_CHARS for ch in text)