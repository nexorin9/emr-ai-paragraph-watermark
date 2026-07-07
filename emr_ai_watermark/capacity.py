"""M1 · 双通道 payload 容量分析器（capacity.py）。

本模块是 M1 双通道水印的 **容量规划辅助**：在执行 ``embed_paragraph`` 之前，
告诉调用方

* 零宽通道（zwc）当前文本长度下**最多可承载多少 bits**；
* 同义改写通道（paraphrase）在 ``paraphrase_swap_count`` 配置下**间接可承载
  多少 bits**；
* 二者合计后的 **total_bits 上限**（受 ``zwc.MAX_PAYLOAD_BITS = 200`` 钳制）；
* baseline / mid / high 三档 ``PayloadSizeProfile``，便于嵌入端按风险偏好自适
  应选取 payload 长度，避免**超容**导致 ``ZwcCapacityError`` 或文本不可读。

约束
====

* 零宽字符采用 U+200B / U+200C / U+200D / U+FEFF 四种：**2 bits / 字符**
  （见 ``zwc.py`` ``_BIT_TO_CHAR``）。
* 零宽通道密度 ``zwc_density ∈ [0, 1]``：默认 ``0.5``（即最多 50% 的文本位置
  插入零宽字符）；过大（>0.5）会显著影响可见文本间距，过小（<0.1）则容量
  不足以支撑典型 12 字节 prompt 指纹。
* 同义改写通道：单段至多 ``paraphrase_swap_count`` 处 swap；每处 swap 估算
  承载 ``log2(num_candidates)`` bits（降级路径下每处 1 bit；为保守估计，
  本模块用 ``BITS_PER_PARAPHRASE_SWAP = 8`` 作为默认上限）。

反拟真纪律
==========

* 推荐 payload 长度仅以「bits / bytes / hex chars」为单位输出，不假设具体
  prompt 内容；
* 测试用例使用占位符 ``<EXAMPLE_*>``，禁止构造真实的批号 / 效期 / 患者化名
  等可被误认为生产的组合。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from .zwc import MAX_PAYLOAD_BITS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量：双通道容量模型参数
# ---------------------------------------------------------------------------

#: 单个 zwc 字符承载的 bits 数（与 zwc.py 的 2 bits/字符映射保持一致）
BITS_PER_ZWC_CHAR: int = 2

#: 单次 paraphrase swap 估算承载的 bits 数（保守估计；实际模型路径下可达
#: 更多，但与降级规则路径一致用 8 bits 兜底）
BITS_PER_PARAPHRASE_SWAP: int = 8

#: 1 byte = 8 bits；1 hex char = 4 bits
BITS_PER_BYTE: int = 8
BITS_PER_HEX_CHAR: int = 4


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class CapacityError(Exception):
    """容量分析模块通用异常基类。"""


class CapacityConfigError(CapacityError):
    """容量参数非法（如 ``zwc_density`` 越界、``paraphrase_swap_count < 0``）。"""


class CapacityTextError(CapacityError):
    """输入文本非法（如非 str / 全空白）。"""


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PayloadSizeProfile:
    """单档 payload 容量画像。

    Attributes:
        name: 档位名称（"baseline" / "mid" / "high"）。
        zwc_bits: 该档位允许零宽通道使用的 bits 上限。
        paraphrase_bits: 该档位允许同义通道使用的 bits 上限。
        total_bits: 该档位合计 bits 上限（受 MAX_PAYLOAD_BITS 钳制）。
        recommended_hex_len: 推荐 hex payload 长度（chars）。
        recommended_bytes: 推荐 bytes payload 长度。
        notes: 人可读说明。
    """

    name: str
    zwc_bits: int
    paraphrase_bits: int
    total_bits: int
    recommended_hex_len: int
    recommended_bytes: int
    notes: str = ""


@dataclass(frozen=True)
class CapacityEstimate:
    """双通道容量估算输出（主返回值）。

    Attributes:
        text_length: 原始可见文本字符数（不计零宽字符）。
        zwc_density: 实际使用的零宽密度（截断到 ``[0, 1]`` 区间）。
        paraphrase_swap_count: 实际使用的同义 swap 数。
        zwc_bits: 零宽通道最大 bits（= ``text_length * zwc_density * 2``）。
        paraphrase_bits: 同义通道估算 bits（= ``swap_count * BITS_PER_PARAPHRASE_SWAP``）。
        total_bits: 双通道合计 bits 上限（受 MAX_PAYLOAD_BITS 钳制）。
        density_factor: 实施因子（文本中可插入 zwc 的字符位置比例）。
        recommended_payload_bytes: 推荐 payload 字节数（保守值）。
        recommended_payload_hex_len: 推荐 payload hex 字符串长度。
        baseline / mid / high: 三档 PayloadSizeProfile。
        warnings: 警告信息列表（密度超限 / 容量不足等）。
    """

    text_length: int
    zwc_density: float
    paraphrase_swap_count: int
    zwc_bits: int
    paraphrase_bits: int
    total_bits: int
    density_factor: float
    recommended_payload_bytes: int
    recommended_payload_hex_len: int
    baseline: PayloadSizeProfile
    mid: PayloadSizeProfile
    high: PayloadSizeProfile
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """序列化为 JSON-safe dict。"""
        return {
            "text_length": self.text_length,
            "zwc_density": self.zwc_density,
            "paraphrase_swap_count": self.paraphrase_swap_count,
            "zwc_bits": self.zwc_bits,
            "paraphrase_bits": self.paraphrase_bits,
            "total_bits": self.total_bits,
            "density_factor": self.density_factor,
            "recommended_payload_bytes": self.recommended_payload_bytes,
            "recommended_payload_hex_len": self.recommended_payload_hex_len,
            "baseline": {
                "name": self.baseline.name,
                "zwc_bits": self.baseline.zwc_bits,
                "paraphrase_bits": self.baseline.paraphrase_bits,
                "total_bits": self.baseline.total_bits,
                "recommended_hex_len": self.baseline.recommended_hex_len,
                "recommended_bytes": self.baseline.recommended_bytes,
                "notes": self.baseline.notes,
            },
            "mid": {
                "name": self.mid.name,
                "zwc_bits": self.mid.zwc_bits,
                "paraphrase_bits": self.mid.paraphrase_bits,
                "total_bits": self.mid.total_bits,
                "recommended_hex_len": self.mid.recommended_hex_len,
                "recommended_bytes": self.mid.recommended_bytes,
                "notes": self.mid.notes,
            },
            "high": {
                "name": self.high.name,
                "zwc_bits": self.high.zwc_bits,
                "paraphrase_bits": self.high.paraphrase_bits,
                "total_bits": self.high.total_bits,
                "recommended_hex_len": self.high.recommended_hex_len,
                "recommended_bytes": self.high.recommended_bytes,
                "notes": self.high.notes,
            },
            "warnings": list(self.warnings),
        }


class ProfileKind(str, Enum):
    """三档容量画像的枚举（与 PayloadSizeProfile.name 对齐）。"""

    BASELINE = "baseline"
    MID = "mid"
    HIGH = "high"


# ---------------------------------------------------------------------------
# 核心：容量估算主入口
# ---------------------------------------------------------------------------


def estimate_dual_channel_capacity(
    text: str,
    zwc_density: float = 0.5,
    paraphrase_swap_count: int = 3,
) -> CapacityEstimate:
    """估算当前文本下双通道水印的容量上限。

    设计原则
    --------
    1. **零宽通道 bits**：``zwc_bits = floor(text_length * zwc_density * 2)``。
       含义：文本最多在 ``zwc_density`` 比例的位置插入零宽字符，每个字符
       携带 2 bits。
    2. **同义通道 bits**：``paraphrase_bits = swap_count * BITS_PER_PARAPHRASE_SWAP``。
       含义：每处 swap 视为一次离散选择（至少 log2(candidates) bits），保守取 8。
    3. **total_bits**：取 ``min(zwc_bits + paraphrase_bits, MAX_PAYLOAD_BITS=200)``；
       这是 ``zwc.py`` 编码器的硬上限。
    4. **三档 profile**：
       * **baseline** — 仅用 zwc 通道的 1/2 capacity（保守、健壮）
       * **mid**      — 仅用 zwc 通道满 capacity（典型场景）
       * **high**     — zwc + paraphrase 双通道合计（最大场景）
    5. **推荐 payload** ：取 ``min(high.total_bits // 4 hex chars, MAX_PAYLOAD_BITS // 4)``
       对应 16 字节（SM3(prompt_hash)[:12] + agent[:2] + month[:2]）。

    Args:
        text: 原始可见文本。
        zwc_density: 零宽通道密度（``[0, 1]``，默认 0.5）。超出范围抛
            ``CapacityConfigError``。
        paraphrase_swap_count: 同义 swap 处数（默认 3；负数抛
            ``CapacityConfigError``）。

    Returns:
        ``CapacityEstimate``。

    Raises:
        CapacityConfigError: 参数非法。
        CapacityTextError: 文本非 str / 全空白。

    Notes:
        * 不修改输入；纯计算；
        * ``warnings`` 字段输出人可读的容量超限/不足提示（如密度 > 0.5 时
          提示「密度偏高、可能影响可读性与 OCR 存活率」）。
    """
    # ---- 1. 参数校验 ----
    if not isinstance(text, str):
        raise CapacityTextError(
            f"text 必须为 str，实际 {type(text).__name__}"
        )
    if not isinstance(zwc_density, (int, float)):
        raise CapacityConfigError(
            f"zwc_density 必须为数值，实际 {type(zwc_density).__name__}"
        )
    if zwc_density < 0.0 or zwc_density > 1.0:
        raise CapacityConfigError(
            f"zwc_density 必须在 [0, 1] 区间，实际 {zwc_density}"
        )
    if not isinstance(paraphrase_swap_count, int):
        raise CapacityConfigError(
            f"paraphrase_swap_count 必须为 int，实际 {type(paraphrase_swap_count).__name__}"
        )
    if paraphrase_swap_count < 0:
        raise CapacityConfigError(
            f"paraphrase_swap_count 必须 >= 0，实际 {paraphrase_swap_count}"
        )

    # ---- 2. 文本长度（去零宽污染 + 去首尾空白） ----
    cleaned = _strip_zwc(text)
    text_length = len(cleaned)
    if text_length == 0 or not cleaned.strip():
        # 空文本或纯空白文本：抛错
        raise CapacityTextError(
            "text 为空、仅含零宽字符或仅含空白字符，无法估算容量"
        )

    # ---- 3. 密度截断（处理浮点边界） ----
    density = max(0.0, min(1.0, float(zwc_density)))

    # ---- 4. 计算双通道 bits ----
    zwc_bits = int(text_length * density * BITS_PER_ZWC_CHAR)
    paraphrase_bits = paraphrase_swap_count * BITS_PER_PARAPHRASE_SWAP
    raw_total = zwc_bits + paraphrase_bits
    total_bits = min(raw_total, MAX_PAYLOAD_BITS)

    # ---- 5. 推荐 payload（hex chars + bytes） ----
    recommended_hex_len = max(0, total_bits // BITS_PER_HEX_CHAR)
    # 钳制到 MAX_PAYLOAD_BITS 对应的 hex 上限
    recommended_hex_len = min(recommended_hex_len, MAX_PAYLOAD_BITS // BITS_PER_HEX_CHAR)
    recommended_bytes = recommended_hex_len // 2  # 1 byte = 2 hex chars

    # ---- 6. 三档 profile ----
    # baseline: 仅 zwc 通道 + 50% 安全冗余（保守）
    # 不主动钳制到 MAX_PAYLOAD_BITS：baseline 的语义是「通道允许承载的容量」，
    # 即便超过 MAX_PAYLOAD_BITS 也保留原值，让调用方对比 high 时的钳制差异。
    baseline_zwc = zwc_bits // 2
    baseline_total = baseline_zwc
    baseline = PayloadSizeProfile(
        name=ProfileKind.BASELINE.value,
        zwc_bits=baseline_zwc,
        paraphrase_bits=0,
        total_bits=baseline_total,
        recommended_hex_len=baseline_total // BITS_PER_HEX_CHAR,
        recommended_bytes=(baseline_total // BITS_PER_HEX_CHAR) // 2,
        notes="conservative: only zwc channel, 50% safety margin",
    )

    # mid: 仅 zwc 通道满 capacity（典型）；同样保留 zwc_bits 原值
    mid_total = zwc_bits
    mid = PayloadSizeProfile(
        name=ProfileKind.MID.value,
        zwc_bits=zwc_bits,
        paraphrase_bits=0,
        total_bits=mid_total,
        recommended_hex_len=mid_total // BITS_PER_HEX_CHAR,
        recommended_bytes=(mid_total // BITS_PER_HEX_CHAR) // 2,
        notes="typical: only zwc channel at full density",
    )

    # high: zwc + paraphrase 双通道合计（最大）；**钳制**到 MAX_PAYLOAD_BITS。
    # 这是 embed 端的硬上限；超出会触发 ZwcCapacityError。
    high_total = min(zwc_bits + paraphrase_bits, MAX_PAYLOAD_BITS)
    high = PayloadSizeProfile(
        name=ProfileKind.HIGH.value,
        zwc_bits=zwc_bits,
        paraphrase_bits=paraphrase_bits,
        total_bits=high_total,
        recommended_hex_len=high_total // BITS_PER_HEX_CHAR,
        recommended_bytes=(high_total // BITS_PER_HEX_CHAR) // 2,
        notes="aggressive: dual-channel combined at full density",
    )

    # ---- 7. 警告 ----
    warnings: List[str] = []
    if density > 0.5:
        warnings.append(
            f"zwc_density={density:.2f} > 0.5：密度偏高，可能影响文本可读性"
        )
    if density < 0.1:
        warnings.append(
            f"zwc_density={density:.2f} < 0.1：密度过低，容量可能不足"
        )
    if text_length < 50:
        warnings.append(
            f"text 仅 {text_length} 字符；短文下推荐 hex payload ≤ "
            f"{high.recommended_hex_len} 字符以确保嵌入成功"
        )
    if zwc_bits < MAX_PAYLOAD_BITS and paraphrase_bits == 0:
        warnings.append(
            "zwc 通道 alone 不足 MAX_PAYLOAD_BITS；建议增大 zwc_density 或 "
            "启用 paraphrase_swap_count > 0 走双通道"
        )

    # ---- 8. density_factor ----
    # 解读：实际「在文本中插入 zwc 的位置比例」= zwc_density（与输入一致，
    # 但钳制到 [0,1]）。这里单独强调「factor」是为了让 report 输出
    # 自描述：「用 density=N 比例的字符位置」而非「zwc_density 数值」。
    density_factor = density

    return CapacityEstimate(
        text_length=text_length,
        zwc_density=density,
        paraphrase_swap_count=paraphrase_swap_count,
        zwc_bits=zwc_bits,
        paraphrase_bits=paraphrase_bits,
        total_bits=total_bits,
        density_factor=density_factor,
        recommended_payload_bytes=recommended_bytes,
        recommended_payload_hex_len=recommended_hex_len,
        baseline=baseline,
        mid=mid,
        high=high,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _strip_zwc(text: str) -> str:
    """剥离文本中已存在的零宽字符（与 ``zwc._strip_existing_zwc`` 同语义）。"""
    # 复用 zwc._ZWC_CHARS 集合保持一致
    from .zwc import _ZWC_CHARS  # local import 避免循环

    return "".join(ch for ch in text if ch not in _ZWC_CHARS)


def recommend_payload_hex_len(
    text: str,
    zwc_density: float = 0.5,
    paraphrase_swap_count: int = 3,
    profile: ProfileKind | str = ProfileKind.HIGH,
) -> int:
    """便捷函数：按指定 profile 返回推荐 hex payload 长度。

    Args:
        text: 原始可见文本。
        zwc_density: 零宽通道密度。
        paraphrase_swap_count: 同义 swap 数。
        profile: ``"baseline"`` / ``"mid"`` / ``"high"`` 之一。

    Returns:
        推荐 hex chars 长度。
    """
    est = estimate_dual_channel_capacity(
        text, zwc_density=zwc_density, paraphrase_swap_count=paraphrase_swap_count
    )
    if isinstance(profile, ProfileKind):
        profile_name = profile.value
    else:
        profile_name = str(profile)
    if profile_name == ProfileKind.BASELINE.value:
        return est.baseline.recommended_hex_len
    if profile_name == ProfileKind.MID.value:
        return est.mid.recommended_hex_len
    if profile_name == ProfileKind.HIGH.value:
        return est.high.recommended_hex_len
    raise CapacityConfigError(
        f"profile 必须是 baseline/mid/high 之一，实际 {profile_name!r}"
    )


def fits_payload(
    text: str,
    payload_bytes_len: int,
    zwc_density: float = 0.5,
) -> bool:
    """判断给定 payload 字节数能否在当前文本中嵌入（不超 200 bits 上限）。

    Args:
        text: 原始可见文本。
        payload_bytes_len: payload 字节数。
        zwc_density: 零宽通道密度。

    Returns:
        True = 容量足够；False = 超容。

    Notes:
        * 仅校验零宽通道：双通道中以零宽为权威（payload 16 字节 ≈ 128 bits
          直接走 zwc 通道即可，paraphrase 通道为冗余）。
        * 边界：``payload_bytes_len * 8 <= zwc_bits`` 时返回 True。
    """
    if payload_bytes_len < 0:
        raise CapacityConfigError(
            f"payload_bytes_len 必须 >= 0，实际 {payload_bytes_len}"
        )
    cleaned = _strip_zwc(text)
    text_length = len(cleaned)
    density = max(0.0, min(1.0, float(zwc_density)))
    zwc_bits = int(text_length * density * BITS_PER_ZWC_CHAR)
    needed_bits = payload_bytes_len * BITS_PER_BYTE
    return needed_bits <= min(zwc_bits, MAX_PAYLOAD_BITS)


__all__ = [
    "BITS_PER_ZWC_CHAR",
    "BITS_PER_PARAPHRASE_SWAP",
    "BITS_PER_BYTE",
    "BITS_PER_HEX_CHAR",
    "CapacityError",
    "CapacityConfigError",
    "CapacityTextError",
    "PayloadSizeProfile",
    "CapacityEstimate",
    "ProfileKind",
    "estimate_dual_channel_capacity",
    "recommend_payload_hex_len",
    "fits_payload",
]
