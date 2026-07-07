"""零宽字符水印解码模块（独立解码侧，与编码器 zwc.py 解耦）。

提供函数：
    * decode_payload_from_zwc(text) -> payload_hex : 主入口，返回 hex 字符串
    * _strip_existing_zwc(text) -> text             : 工具：剥离文本中已存在的零宽字符
    * _validate_zwc_stream(stream) -> list[int]     : 工具：校验零宽字符流并解析为 bits

设计要点：
    * 返回 hex 字符串而非 bytes（便于嵌入审计日志 / JSON 序列化）。
    * 文本中含可见非零宽字符时，仅解码零宽段并 WARN 提示（不抛异常）。
    * 空流 → ZwcEmptyError；> 200 bits → ZwcCapacityError；bits 非 8 倍数且截断后为 0 → ZwcError。
    * 与 zwc.py 共用 _bits_to_zwc_chars 反向映射：_validate_zwc_stream 把 ZWC 字符流
      还原为 bits 列表（与 zwc.py._validate_zwc_stream 语义一致；本模块独立维护便于
      在不解码侧依赖编码器的前提下替换 / 单测）。

容量边界（与 zwc.py.MAX_PAYLOAD_BITS 对齐）：
    * payload 长度 0 字节 → ZwcEmptyError
    * payload 长度 1–25 字节 → 正常解码
    * payload 长度 > 25 字节 → ZwcCapacityError
    * 零宽流 < 4 chars（即 < 8 bits）→ 截断为 0 → ZwcError
    * 零宽流 4–100 chars（8–200 bits）→ 截断到 8 倍数后解码
    * 零宽流 > 100 chars（> 200 bits）→ ZwcCapacityError
"""

from __future__ import annotations

import logging
from typing import List

from .zwc import (
    _ZWC_CHARS,
    _bits_to_payload,
    ZwcEmptyError,
    ZwcCapacityError,
    ZwcError,
    MAX_PAYLOAD_BITS,
)

logger = logging.getLogger(__name__)

__all__ = [
    "decode_payload_from_zwc",
    "_strip_existing_zwc",
    "_validate_zwc_stream",
]


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _strip_existing_zwc(text: str) -> str:
    """剥离文本中已存在的零宽字符。

    等价于 ``zwc.py._strip_existing_zwc``，本模块独立实现以便：
        * 解码侧不强制依赖编码器私有符号；
        * 后续若需调整剥离策略（如保留 BOM 标记）只改本文件；
        * 单元测试可独立 mock。

    Args:
        text: 任意字符串（可含零宽字符）。

    Returns:
        去除四种零宽字符（U+200B / U+200C / U+200D / U+FEFF）后的字符串。
    """
    return "".join(ch for ch in text if ch not in _ZWC_CHARS)


def _validate_zwc_stream(stream: str) -> List[int]:
    """校验零宽字符流并解析为 bits 列表。

    实现要点：
        * 流为空 → ZwcEmptyError。
        * 含非零宽字符 → ZwcError。
        * bits 长度 > MAX_PAYLOAD_BITS → ZwcCapacityError。
        * 字符 → 2 bits 的映射与 ``zwc.py._BIT_TO_CHAR`` 一致（00/01/10/11）。

    Args:
        stream: 仅由四种零宽字符组成的字符串。

    Returns:
        bits 列表（每个元素 0/1），长度 = 2 * len(stream)。
    """
    if not stream:
        raise ZwcEmptyError("零宽字符流为空")

    # 字符 → 2-bit 索引映射（与 zwc.py._BIT_TO_CHAR 顺序一致）
    char_to_bit: dict = {
        "​": 0,  # ZERO WIDTH SPACE           → 00
        "‌": 1,  # ZERO WIDTH NON-JOINER      → 01
        "‍": 2,  # ZERO WIDTH JOINER          → 10
        "﻿": 3,  # ZERO WIDTH NO-BREAK SPACE  → 11
    }

    bits: List[int] = []
    for ch in stream:
        if ch not in char_to_bit:
            raise ZwcError(f"流中包含非零宽字符：{ch!r}")
        idx = char_to_bit[ch]
        bits.append((idx >> 1) & 1)
        bits.append(idx & 1)

    if len(bits) > MAX_PAYLOAD_BITS:
        raise ZwcCapacityError(
            f"零宽流解析后 bits={len(bits)}，超出上限 {MAX_PAYLOAD_BITS}"
        )
    return bits


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def decode_payload_from_zwc(
    text: str,
    *,
    warn_on_pollution: bool = True,
) -> str:
    """从含零宽字符流的文本中提取并解码 payload，返回 hex 字符串。

    解码策略：
        1. 扫描文本，识别零宽字符（保留 ZWC 段，剥离可见字符）。
        2. 若文本中含可见非零宽字符，依 ``warn_on_pollution`` 决定是否 WARN 提示。
        3. 解析零宽流 → bits → payload bytes → hex 字符串。

    与 ``zwc.py.decode_zwc_to_payload`` 的差异：
        * 返回 hex 字符串（而非 bytes），便于 JSON / 审计日志序列化。
        * 含可见字符污染时 WARN（而非静默通过）。
        * 非字符串输入显式抛 TypeError。

    Args:
        text: 含零宽字符流的文本（可含可见字符）。
        warn_on_pollution: 是否在含非零宽污染时 WARN（默认 True）。

    Returns:
        payload 的 hex 字符串（不含 '0x' 前缀）。

    Raises:
        TypeError: text 非 str 类型。
        ZwcEmptyError: 文本中无零宽字符。
        ZwcCapacityError: 零宽流解析后 bits > MAX_PAYLOAD_BITS。
        ZwcError: bits 长度非 8 倍数且截断后为 0 / 其它解析错误。
    """
    if not isinstance(text, str):
        raise TypeError(f"text 必须为 str，实际 {type(text).__name__}")

    # 分离零宽字符与可见字符
    zwc_stream_parts: List[str] = []
    visible_chars = 0
    for ch in text:
        if ch in _ZWC_CHARS:
            zwc_stream_parts.append(ch)
        else:
            visible_chars += 1

    if not zwc_stream_parts:
        raise ZwcEmptyError("文本中无零宽字符")

    if visible_chars > 0 and warn_on_pollution:
        logger.warning(
            "检测到文本中混入 %d 个可见非零宽字符；仅解码零宽段（忽略可见段）",
            visible_chars,
        )

    stream = "".join(zwc_stream_parts)
    bits = _validate_zwc_stream(stream)

    # 处理 bits 长度非 8 倍数：截断到最近的 8 倍数（保守策略）
    if len(bits) % 8 != 0:
        truncated = (len(bits) // 8) * 8
        if truncated == 0:
            raise ZwcError(
                f"bits 长度 {len(bits)} 非 8 倍数且截断后为 0，无法还原 payload"
            )
        bits = bits[:truncated]

    payload_bytes = _bits_to_payload(bits)
    return payload_bytes.hex()