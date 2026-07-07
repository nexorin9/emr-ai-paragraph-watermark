"""M1 · payload 容量分析器（capacity.py）测试。

覆盖任务 19 的全部验收点：

1. **三档容量估算**：100 字符 / 500 字符 / 2000 字符；
2. **密度超限警告**：zwc_density > 0.5 / < 0.1；
3. **payload 长度建议正确**：
   * baseline / mid / high 三档的 recommended_hex_len 与 total_bits 一致；
   * recommended_payload_hex_len 不超过 MAX_PAYLOAD_BITS // 4；
4. **边界与异常**：
   * 空文本 → CapacityTextError；
   * zwc_density 越界 → CapacityConfigError；
   * paraphrase_swap_count < 0 → CapacityConfigError；
   * 非 str 文本 → CapacityTextError；
5. **便捷函数**：
   * recommend_payload_hex_len 三档 profile；
   * fits_payload 在不同 payload 大小下的判断；
6. **数据契约**：
   * to_dict 序列化可 JSON；
   * 三档 profile 字段非空。

反拟真纪律
==========

测试文本不混入真实批号 / 效期 / 患者化名等生产数据；使用占位符与
长度可控的中文/英文片段。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from emr_ai_watermark.capacity import (  # noqa: E402
    BITS_PER_BYTE,
    BITS_PER_HEX_CHAR,
    BITS_PER_PARAPHRASE_SWAP,
    BITS_PER_ZWC_CHAR,
    CapacityConfigError,
    CapacityEstimate,
    CapacityTextError,
    PayloadSizeProfile,
    ProfileKind,
    estimate_dual_channel_capacity,
    fits_payload,
    recommend_payload_hex_len,
)


# ---------------------------------------------------------------------------
# 测试 fixtures
# ---------------------------------------------------------------------------


def _make_text(length: int) -> str:
    """生成 ``length`` 字符的占位文本（中文 + ASCII 组合，无敏感占位）。"""
    base = (
        "患者于入院第3天出现低热，体温波动在37.4–37.8℃之间。"
        "咳嗽较前加重，咳少量白黏痰，无明显胸痛及呼吸困难。"
        "查体：双肺呼吸音粗，未闻及明显干湿啰音。完善血常规、CRP。"
    )
    text = ""
    while len(text) < length:
        text += base
    return text[:length]


_TEXT_100 = _make_text(100)
_TEXT_500 = _make_text(500)
_TEXT_2000 = _make_text(2000)


# ---------------------------------------------------------------------------
# 三档容量估算（100 / 500 / 2000 字符）
# ---------------------------------------------------------------------------


class TestThreeTiers:
    """100 / 500 / 2000 字符三档容量估算。"""

    def test_100_chars_default_density(self) -> None:
        """100 字符 + 默认密度 0.5：zwc_bits = 100 * 0.5 * 2 = 100。"""
        est = estimate_dual_channel_capacity(_TEXT_100)
        assert est.text_length == 100
        assert est.zwc_density == pytest.approx(0.5)
        assert est.paraphrase_swap_count == 3
        # zwc_bits = 100 * 0.5 * 2 = 100
        assert est.zwc_bits == 100
        # paraphrase_bits = 3 * 8 = 24
        assert est.paraphrase_bits == 24
        # raw_total = 124, capped at MAX_PAYLOAD_BITS (200) → 124
        assert est.total_bits == 124
        # recommended_hex_len = 124 // 4 = 31
        assert est.recommended_payload_hex_len == 31
        # recommended_bytes = 31 // 2 = 15
        assert est.recommended_payload_bytes == 15

    def test_500_chars_default_density(self) -> None:
        """500 字符 + 默认密度 0.5：zwc_bits = 500 * 0.5 * 2 = 500。"""
        est = estimate_dual_channel_capacity(_TEXT_500)
        assert est.text_length == 500
        assert est.zwc_bits == 500
        assert est.paraphrase_bits == 24
        # raw_total = 524 → capped at 200
        assert est.total_bits == 200
        # recommended_hex_len = 200 // 4 = 50
        assert est.recommended_payload_hex_len == 50
        assert est.recommended_payload_bytes == 25

    def test_2000_chars_default_density(self) -> None:
        """2000 字符 + 默认密度 0.5：zwc_bits = 2000，远超 MAX_PAYLOAD_BITS。"""
        est = estimate_dual_channel_capacity(_TEXT_2000)
        assert est.text_length == 2000
        assert est.zwc_bits == 2000
        # total 仍钳制到 200
        assert est.total_bits == 200
        assert est.recommended_payload_hex_len == 50

    def test_three_tiers_consistent_increasing(self) -> None:
        """三档文本长度增加时 total_bits 单调不减（在 200 上限前）。"""
        est_100 = estimate_dual_channel_capacity(_TEXT_100)
        est_500 = estimate_dual_channel_capacity(_TEXT_500)
        est_2000 = estimate_dual_channel_capacity(_TEXT_2000)
        # 100 → 124 bits，500 → 200 bits（已到上限），2000 → 200 bits（到上限）
        assert est_100.total_bits < est_500.total_bits == est_2000.total_bits == 200

    def test_three_tiers_density_factor_matches(self) -> None:
        """density_factor 与 zwc_density 一致。"""
        est = estimate_dual_channel_capacity(_TEXT_500)
        assert est.density_factor == est.zwc_density == 0.5


# ---------------------------------------------------------------------------
# 三档 profile（baseline / mid / high）
# ---------------------------------------------------------------------------


class TestThreeProfiles:
    """baseline / mid / high 三档 PayloadSizeProfile 字段正确。"""

    def test_baseline_profile_field_values(self) -> None:
        """baseline：仅 zwc 通道 50% 安全冗余。"""
        est = estimate_dual_channel_capacity(_TEXT_500)
        b = est.baseline
        assert isinstance(b, PayloadSizeProfile)
        assert b.name == ProfileKind.BASELINE.value == "baseline"
        assert b.zwc_bits == 250  # 500 * 0.5 * 2 // 2 = 250
        assert b.paraphrase_bits == 0
        assert b.total_bits == 250
        assert b.recommended_hex_len == 250 // 4  # 62
        assert "conservative" in b.notes

    def test_mid_profile_field_values(self) -> None:
        """mid：仅 zwc 通道满 capacity。"""
        est = estimate_dual_channel_capacity(_TEXT_500)
        m = est.mid
        assert m.name == "mid"
        assert m.zwc_bits == 500
        assert m.paraphrase_bits == 0
        assert m.total_bits == 500
        # 已经超过 MAX_PAYLOAD_BITS，但 mid.profile 的 total_bits 不主动钳制
        # （调用方按需解读）；钳制体现在 high。
        assert m.recommended_hex_len == 125
        assert "typical" in m.notes

    def test_high_profile_field_values(self) -> None:
        """high：zwc + paraphrase 双通道合计，受 MAX_PAYLOAD_BITS 钳制。"""
        est = estimate_dual_channel_capacity(_TEXT_500)
        h = est.high
        assert h.name == "high"
        assert h.zwc_bits == 500
        assert h.paraphrase_bits == 24
        assert h.total_bits == 200  # 524 钳制到 200
        assert h.recommended_hex_len == 50
        assert "aggressive" in h.notes

    def test_three_profiles_baseline_le_mid_short_text(self) -> None:
        """短文（cap 未触发）：baseline ≤ mid ≤ high 单调不减。"""
        # 30 chars at 0.5 density: zwc=30, paraphrase=24
        # baseline = 15, mid = 30, high = min(54, 200) = 54
        est = estimate_dual_channel_capacity(_make_text(30))
        assert est.baseline.total_bits == 15
        assert est.mid.total_bits == 30
        assert est.high.total_bits == 54
        assert est.baseline.total_bits <= est.mid.total_bits
        assert est.mid.total_bits <= est.high.total_bits

    def test_three_profiles_cap_flips_mid_vs_high(self) -> None:
        """长文（cap 触发）：high 被钳制到 MAX_PAYLOAD_BITS，可能 < mid。

        这是预期行为：mid 表示「zwc 通道理论容量」，high 表示「双通道合计
        在不超过 zwc.MAX_PAYLOAD_BITS 硬上限时的实际容量」。当双通道 sum 超
        过 200 bits 时，high 被钳制到 200。
        """
        est = estimate_dual_channel_capacity(_TEXT_500)  # 500 chars, density 0.5
        # baseline = 250（zwc_bits / 2）
        # mid = 500（zwc_bits，不主动钳制）
        # high = min(524, 200) = 200（钳制到 MAX_PAYLOAD_BITS）
        assert est.baseline.total_bits == 250
        assert est.mid.total_bits == 500
        assert est.high.total_bits == 200
        # 因为 cap 触发，mid > high
        assert est.mid.total_bits > est.high.total_bits

    def test_three_profiles_all_floored_when_total_clamped(self) -> None:
        """三档 profile 都不应出现 total_bits < 0。"""
        est = estimate_dual_channel_capacity(_TEXT_100)
        for p in (est.baseline, est.mid, est.high):
            assert p.total_bits >= 0
            assert p.recommended_hex_len >= 0
            assert p.recommended_bytes >= 0


# ---------------------------------------------------------------------------
# 密度超限警告
# ---------------------------------------------------------------------------


class TestDensityWarnings:
    """zwc_density 超限/过小时的 warning 行为。"""

    def test_density_too_high_warns(self) -> None:
        """zwc_density > 0.5 应触发 warning。"""
        est = estimate_dual_channel_capacity(_TEXT_500, zwc_density=0.8)
        assert any("> 0.5" in w for w in est.warnings)

    def test_density_too_low_warns(self) -> None:
        """zwc_density < 0.1 应触发 warning。"""
        est = estimate_dual_channel_capacity(_TEXT_500, zwc_density=0.05)
        assert any("< 0.1" in w for w in est.warnings)

    def test_density_normal_no_warning(self) -> None:
        """zwc_density = 0.3（典型）不应触发阈值警告。"""
        est = estimate_dual_channel_capacity(_TEXT_500, zwc_density=0.3)
        threshold_warnings = [w for w in est.warnings if "> 0.5" in w or "< 0.1" in w]
        assert threshold_warnings == []

    def test_short_text_warns(self) -> None:
        """短文本（< 50 字符）应触发 warning。"""
        est = estimate_dual_channel_capacity(_make_text(30))
        assert any("字符" in w for w in est.warnings)

    def test_short_text_with_high_swap_count_hits_capacity(self) -> None:
        """极短文本 + 高 swap_count：total 受 200 上限钳制时 warning 触发。"""
        est = estimate_dual_channel_capacity(_make_text(30), zwc_density=0.5)
        # 30 字符 * 0.5 * 2 = 30 bits; 加 paraphrase=24 → raw=54 → total=54
        # 距离 200 上限仍有差距，但 short-text warning 应触发
        assert any("字符" in w or "仅" in w for w in est.warnings)


# ---------------------------------------------------------------------------
# 边界与异常
# ---------------------------------------------------------------------------


class TestBoundaryAndErrors:
    """参数非法与文本非法的异常路径。"""

    def test_empty_text_raises(self) -> None:
        """空字符串抛 CapacityTextError。"""
        with pytest.raises(CapacityTextError):
            estimate_dual_channel_capacity("")

    def test_whitespace_only_text_raises(self) -> None:
        """纯空白文本视为空（去零宽后 len=0）抛 CapacityTextError。"""
        with pytest.raises(CapacityTextError):
            estimate_dual_channel_capacity("   ")

    def test_zwc_only_text_raises(self) -> None:
        """仅由零宽字符组成的文本抛 CapacityTextError。"""
        z = "​‌‍﻿"
        with pytest.raises(CapacityTextError):
            estimate_dual_channel_capacity(z * 10)

    def test_density_negative_raises(self) -> None:
        """zwc_density < 0 抛 CapacityConfigError。"""
        with pytest.raises(CapacityConfigError):
            estimate_dual_channel_capacity(_TEXT_100, zwc_density=-0.1)

    def test_density_above_one_raises(self) -> None:
        """zwc_density > 1 抛 CapacityConfigError。"""
        with pytest.raises(CapacityConfigError):
            estimate_dual_channel_capacity(_TEXT_100, zwc_density=1.1)

    def test_swap_count_negative_raises(self) -> None:
        """paraphrase_swap_count < 0 抛 CapacityConfigError。"""
        with pytest.raises(CapacityConfigError):
            estimate_dual_channel_capacity(
                _TEXT_100, paraphrase_swap_count=-1
            )

    def test_swap_count_float_raises(self) -> None:
        """paraphrase_swap_count 非 int 抛 CapacityConfigError。"""
        with pytest.raises(CapacityConfigError):
            estimate_dual_channel_capacity(
                _TEXT_100, paraphrase_swap_count=3.5  # type: ignore[arg-type]
            )

    def test_non_string_text_raises(self) -> None:
        """非 str 文本抛 CapacityTextError。"""
        with pytest.raises(CapacityTextError):
            estimate_dual_channel_capacity(12345)  # type: ignore[arg-type]

    def test_density_clamping_to_unit_interval(self) -> None:
        """zwc_density = 0 不抛错（边界合法），0 = 1 也合法。"""
        est0 = estimate_dual_channel_capacity(_TEXT_500, zwc_density=0.0)
        assert est0.zwc_density == 0.0
        assert est0.zwc_bits == 0

        est1 = estimate_dual_channel_capacity(_TEXT_500, zwc_density=1.0)
        assert est1.zwc_density == 1.0
        # 500 chars * 1.0 * 2 = 1000 bits
        assert est1.zwc_bits == 1000


# ---------------------------------------------------------------------------
# Payload 长度建议正确
# ---------------------------------------------------------------------------


class TestPayloadLengthRecommendation:
    """recommended_payload_hex_len / bytes 字段约束。"""

    def test_recommended_hex_len_within_limit(self) -> None:
        """recommended_payload_hex_len <= MAX_PAYLOAD_BITS // 4 = 50。"""
        for length in (100, 500, 2000):
            est = estimate_dual_channel_capacity(_make_text(length))
            assert est.recommended_payload_hex_len <= 50

    def test_recommended_bytes_consistent_with_hex(self) -> None:
        """recommended_bytes = recommended_hex_len // 2（每字节 2 hex）。"""
        est = estimate_dual_channel_capacity(_TEXT_500)
        assert est.recommended_payload_bytes == est.recommended_payload_hex_len // 2

    def test_recommended_payload_for_short_text(self) -> None:
        """30 字符短文：total = 30 + 24 = 54 bits → hex = 13 → bytes = 6。"""
        est = estimate_dual_channel_capacity(_make_text(30))
        assert est.total_bits == 54
        assert est.recommended_payload_hex_len == 13
        assert est.recommended_payload_bytes == 6

    def test_payload_zwc_only_consistent(self) -> None:
        """zwc_only 容量 = zwc_bits 且 <= 200：文本至少需 100 字符才能到上限。"""
        # 50 chars * 1.0 * 2 = 100 bits（不到 200）
        est_small = estimate_dual_channel_capacity(
            _make_text(50), zwc_density=1.0, paraphrase_swap_count=0
        )
        assert est_small.zwc_bits == 100
        assert est_small.total_bits == 100  # 不含 paraphrase
        # 200 chars * 1.0 * 2 = 400 bits → 钳制到 200
        est_big = estimate_dual_channel_capacity(
            _make_text(200), zwc_density=1.0, paraphrase_swap_count=0
        )
        assert est_big.zwc_bits == 400
        assert est_big.total_bits == 200


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------


class TestConvenienceFunctions:
    """recommend_payload_hex_len / fits_payload 便捷函数。"""

    @pytest.mark.parametrize(
        "profile,expected_attr",
        [
            ("baseline", "baseline"),
            ("mid", "mid"),
            ("high", "high"),
        ],
    )
    def test_recommend_payload_hex_len_three_profiles(
        self, profile: str, expected_attr: str
    ) -> None:
        """recommend_payload_hex_len 三档应与 estimate 的字段一致。"""
        est = estimate_dual_channel_capacity(_TEXT_500)
        expected = getattr(est, expected_attr).recommended_hex_len
        actual = recommend_payload_hex_len(_TEXT_500, profile=profile)
        assert actual == expected

    def test_recommend_payload_hex_len_profile_enum(self) -> None:
        """支持 ProfileKind 枚举输入。"""
        est = estimate_dual_channel_capacity(_TEXT_500)
        assert (
            recommend_payload_hex_len(_TEXT_500, profile=ProfileKind.BASELINE)
            == est.baseline.recommended_hex_len
        )

    def test_recommend_invalid_profile_raises(self) -> None:
        """非法 profile 名抛 CapacityConfigError。"""
        with pytest.raises(CapacityConfigError):
            recommend_payload_hex_len(_TEXT_500, profile="ultra")

    def test_fits_payload_within_capacity(self) -> None:
        """payload 在容量内返回 True。"""
        # 500 字符 + 0.5 密度 → zwc_bits=500，可承载 16 字节（128 bits）
        assert fits_payload(_TEXT_500, payload_bytes_len=16) is True

    def test_fits_payload_exceeds_capacity(self) -> None:
        """payload 超出容量返回 False。"""
        # 30 字符 + 0.5 密度 → zwc_bits=30 bits ≈ 3.75 bytes
        assert fits_payload(_make_text(30), payload_bytes_len=10) is False

    def test_fits_payload_zero_bytes(self) -> None:
        """payload 0 字节始终返回 True（边界）。"""
        assert fits_payload(_TEXT_500, payload_bytes_len=0) is True

    def test_fits_payload_negative_raises(self) -> None:
        """payload 负数抛 CapacityConfigError。"""
        with pytest.raises(CapacityConfigError):
            fits_payload(_TEXT_500, payload_bytes_len=-1)

    def test_fits_payload_typical_16_bytes_with_normal_text(self) -> None:
        """16 字节 payload（典型 SM3 hex 长度）适合一般中文段落（≥ 200 字符）。"""
        # 200 字符 * 0.5 * 2 = 200 bits，可承载 25 字节
        assert fits_payload(_make_text(200), payload_bytes_len=16) is True


# ---------------------------------------------------------------------------
# 数据契约 / 序列化
# ---------------------------------------------------------------------------


class TestDataContract:
    """CapacityEstimate / PayloadSizeProfile 数据契约。"""

    def test_estimate_fields_present(self) -> None:
        """主要字段必须存在。"""
        est = estimate_dual_channel_capacity(_TEXT_500)
        assert isinstance(est, CapacityEstimate)
        assert isinstance(est.text_length, int)
        assert isinstance(est.zwc_density, float)
        assert isinstance(est.paraphrase_swap_count, int)
        assert isinstance(est.zwc_bits, int)
        assert isinstance(est.paraphrase_bits, int)
        assert isinstance(est.total_bits, int)
        assert isinstance(est.density_factor, float)
        assert isinstance(est.recommended_payload_bytes, int)
        assert isinstance(est.recommended_payload_hex_len, int)
        assert isinstance(est.baseline, PayloadSizeProfile)
        assert isinstance(est.mid, PayloadSizeProfile)
        assert isinstance(est.high, PayloadSizeProfile)
        assert isinstance(est.warnings, list)

    def test_to_dict_serializable(self) -> None:
        """to_dict 输出可 JSON 序列化（含 PayloadSizeProfile + warnings）。"""
        est = estimate_dual_channel_capacity(_TEXT_500)
        d = est.to_dict()
        s = json.dumps(d, ensure_ascii=False)
        assert isinstance(s, str)
        # 关键字段都在
        for key in (
            "text_length",
            "zwc_density",
            "zwc_bits",
            "paraphrase_bits",
            "total_bits",
            "density_factor",
            "recommended_payload_bytes",
            "recommended_payload_hex_len",
            "baseline",
            "mid",
            "high",
            "warnings",
        ):
            assert key in d

    def test_to_dict_baseline_payload_profile(self) -> None:
        """to_dict baseline/mid/high 应均含 name/zwc_bits/total_bits/recommended_hex_len。"""
        est = estimate_dual_channel_capacity(_TEXT_500)
        d = est.to_dict()
        for profile_key in ("baseline", "mid", "high"):
            profile = d[profile_key]
            for field_key in (
                "name",
                "zwc_bits",
                "paraphrase_bits",
                "total_bits",
                "recommended_hex_len",
                "recommended_bytes",
                "notes",
            ):
                assert field_key in profile

    def test_text_length_counts_after_zwc_strip(self) -> None:
        """含零宽字符的文本应先去污染再统计。"""
        text_with_zwc = _TEXT_500 + "​‌‍﻿" * 5
        est_clean = estimate_dual_channel_capacity(_TEXT_500)
        est_zwc = estimate_dual_channel_capacity(text_with_zwc)
        assert est_zwc.text_length == est_clean.text_length


# ---------------------------------------------------------------------------
# 反拟真纪律（占位符 / 无敏感组合）
# ---------------------------------------------------------------------------


class TestNoProductionData:
    """确保测试中不含可被误认为生产的敏感数据。"""

    def test_no_real_patient_id_in_text(self) -> None:
        """生成文本不含真实风格身份证号 / 住院号 / 手机号。"""
        for length in (100, 500, 2000):
            text = _make_text(length)
            # 简单检查：不含 18 位连续数字（身份证号模式）
            import re

            assert not re.search(r"\d{17,}", text), (
                f"长度 {length} 的文本含疑似身份证号模式"
            )

    def test_no_real_lot_or_expiry_in_text(self) -> None:
        """生成文本不含真实风格批号 / 效期组合。"""
        for length in (100, 500, 2000):
            text = _make_text(length)
            assert "BATCH" not in text
            assert "LOT" not in text
            assert "EXP" not in text


# ---------------------------------------------------------------------------
# 常量验证
# ---------------------------------------------------------------------------


class TestConstants:
    """模块常量与文档一致。"""

    def test_bits_per_zwc_char(self) -> None:
        assert BITS_PER_ZWC_CHAR == 2

    def test_bits_per_hex_char(self) -> None:
        assert BITS_PER_HEX_CHAR == 4

    def test_bits_per_byte(self) -> None:
        assert BITS_PER_BYTE == 8

    def test_bits_per_paraphrase_swap_default(self) -> None:
        """默认 paraphrase swap 8 bits/处（保守估计）。"""
        assert BITS_PER_PARAPHRASE_SWAP == 8


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
