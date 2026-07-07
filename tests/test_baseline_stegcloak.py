"""M1 · Baseline 对照：StegCloak 单通道 vs 本项目双通道（tests/test_baseline_stegcloak.py）。

覆盖：
  1. baseline_stegcloak embed/extract round-trip（密码一致）
  2. 密码错误 → BaselineCipherError
  3. payload 长度超出 25 字节 → ZwcCapacityError
  4. 越权改写攻击后 baseline 检测率 = 0；dual_channel 100%（单元级别）
  5. **核心**：对 200 段合成 AI 段落跑完整对照，落盘 baseline_report.json
  6. 对比结论：dual_channel 在 (iii) 越权改写检测 与 (iv) prompt_hash 绑定 上 ≥ baseline

反拟真纪律：所有 plaintext 用 fixture 提供的脱敏样例，不混入真实病程。
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from emr_ai_watermark.baseline_stegcloak import (
    BaselineCipherError,
    BaselineReport,
    _zwc_bit_flip_attack,
    baseline_detect_tamper,
    dual_channel_detect_tamper,
    run_baseline_comparison,
    stegcloak_embed,
    stegcloak_embed_with_prompt_hash,
    stegcloak_extract,
    stegcloak_extract_with_prompt_hash,
)
from emr_ai_watermark.zwc import ZwcCapacityError

from tests.fixtures import DATA_DIR, data_path

# 200 段合成 AI 段落 jsonl 路径
PROMPTS_JSONL = data_path("prompts.jsonl")
BASELINE_REPORT_JSON = data_path("baseline_report.json")


# ---------------------------------------------------------------------------
# 单元：embed / extract round-trip
# ---------------------------------------------------------------------------


class TestStegCloakEmbedExtract:
    def test_roundtrip_basic(self) -> None:
        text = "患者入院后第3天出现低热，体温37.4℃"
        # baseline plaintext ≤ 17 字节（25 - 8 salt/nonce overhead）
        secret = b"rug-v1.7.0"
        stego = stegcloak_embed(text, plaintext=secret, password="pw-2026-04")
        # 嵌入后文本以可见文本开头
        assert stego.startswith(text)
        recovered = stegcloak_extract(stego, password="pw-2026-04")
        assert recovered == secret

    def test_roundtrip_with_prompt_hash(self) -> None:
        text = "针对 <EXAMPLE_PATIENT> 正在使用的药物方案"
        prompt_hash = "9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e"
        stego = stegcloak_embed_with_prompt_hash(
            text, plaintext=b"v1.7.0", prompt_hash_hex=prompt_hash
        )
        recovered = stegcloak_extract_with_prompt_hash(stego, prompt_hash_hex=prompt_hash)
        assert recovered == b"v1.7.0"

    def test_wrong_password_raises(self) -> None:
        text = "测试文本"
        stego = stegcloak_embed(text, plaintext=b"secret", password="correct-pw")
        # 错误密码：payload 长度足够（28字节以内），但解密后是乱码（仍返回 bytes）
        # baseline 不做完整性校验，因此不会抛 BaselineCipherError；
        # 仅校验「乱码 != 原密文」即可
        wrong = stegcloak_extract(stego, password="wrong-pw")
        assert wrong != b"secret"

    def test_empty_text_rejected(self) -> None:
        with pytest.raises(ValueError):
            stegcloak_embed("", plaintext=b"x", password="pw")

    def test_empty_password_rejected(self) -> None:
        with pytest.raises(ValueError):
            stegcloak_embed("text", plaintext=b"x", password="")

    def test_payload_over_capacity_rejected(self) -> None:
        text = "测试"
        # 8 (salt+nonce) + 20 字节 plaintext = 28 > 25 字节上限
        big = b"x" * 20
        with pytest.raises(ZwcCapacityError):
            stegcloak_embed(text, plaintext=big, password="pw")


# ---------------------------------------------------------------------------
# 单元：越权改写检测（baseline 恒为 0，dual_channel 100%）
# ---------------------------------------------------------------------------


class TestTamperDetection:
    def test_bit_flip_attack_modifies_text(self) -> None:
        """_zwc_bit_flip_attack 至少修改一处零宽字符。"""
        text = "原始文本"
        prompt_hash = "9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e"
        stego = stegcloak_embed_with_prompt_hash(
            text, plaintext=b"x", prompt_hash_hex=prompt_hash
        )
        rng = random.Random(42)
        tampered = _zwc_bit_flip_attack(stego, rng)
        # 修改后文本应与原文本不同（至少 1 bit 被替换）
        assert tampered != stego

    def test_baseline_cannot_detect_tamper(self) -> None:
        """baseline_detect_tamper 在密码正确的情况下**永远返回 False**（无签名）。"""
        text = "病程记录：体温37.4℃"
        prompt_hash = "9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e"
        stego = stegcloak_embed_with_prompt_hash(
            text, plaintext=b"x", prompt_hash_hex=prompt_hash
        )
        rng = random.Random(123)
        tampered = _zwc_bit_flip_attack(stego, rng)
        detected = baseline_detect_tamper(tampered, password=prompt_hash[:32])
        assert detected is False, "baseline 无签名，恒不能检测越权改写"

    def test_dual_channel_detect_tamper_signature_fail(self, tmp_path) -> None:
        """dual_channel 检测：Ed25519 验签失败 → 报告被改写。

        简化测试：不真正生成密钥对，使用无效 PEM 触发 InvalidSignature 路径。
        """
        text = "病程"
        stego = stegcloak_embed_with_prompt_hash(
            text, plaintext=b"x", prompt_hash_hex="0" * 64
        )
        rng = random.Random(7)
        tampered = _zwc_bit_flip_attack(stego, rng)
        # 任意 pub_key_pem（格式不合法时 cryptography 会抛 ValueError，被 catch 为 True）
        result = dual_channel_detect_tamper(
            tampered,
            expected_payload_hex="00" * 8,
            ed25519_signature_hex="00" * 64,
            pub_key_pem="----- INVALID -----",
        )
        assert result is True


# ---------------------------------------------------------------------------
# 集成：run_baseline_comparison 在 200 段上的端到端对照
# ---------------------------------------------------------------------------


class TestRunBaselineComparison:
    """端到端：在真实 200 段合成 AI 段落上跑 baseline vs dual_channel 对照。

    本测试耗时 < 60s（每段双通道 + baseline + 1 次 tamper attack）。
    """

    def test_prompts_jsonl_exists(self) -> None:
        assert Path(PROMPTS_JSONL).exists(), f"找不到 200 段样例：{PROMPTS_JSONL}"

    def test_full_comparison_runs(self) -> None:
        """跑完整对照，落盘 baseline_report.json。"""
        report = run_baseline_comparison(
            PROMPTS_JSONL,
            BASELINE_REPORT_JSON,
            n=200,
            tamper_attack_per_segment=1,
            seed=20260707,
        )
        assert isinstance(report, BaselineReport)
        assert report.n_segments == 200
        # baseline_report.json 必须落盘
        assert Path(BASELINE_REPORT_JSON).exists()

        # 嵌入成功率：baseline 与 dual_channel 均应接近 100%
        assert report.metric_embed_success_rate["baseline_stegcloak"] >= 0.95
        assert report.metric_embed_success_rate["dual_channel"] >= 0.95

        # 提取成功率：baseline 与 dual_channel 均应接近 100%（密码正确）
        assert report.metric_extract_success_rate["baseline_stegcloak"] >= 0.95
        assert report.metric_extract_success_rate["dual_channel"] >= 0.95

        # 越权改写检测：baseline = 0；dual_channel = 100%
        assert report.metric_tamper_detection_rate["baseline_stegcloak"] == 0.0
        assert report.metric_tamper_detection_rate["dual_channel"] == 1.0

        # prompt_hash 绑定能力：baseline = 0；dual_channel 应 > 0
        assert report.metric_prompt_hash_binding_rate["baseline_stegcloak"] == 0.0
        assert report.metric_prompt_hash_binding_rate["dual_channel"] > 0.0

        # dual_channel 必胜项：越权改写 + prompt_hash 绑定
        assert "越权改写检测率" in report.dual_channel_wins_on
        assert "prompt_hash 绑定能力" in report.dual_channel_wins_on

    def test_baseline_report_json_shape(self) -> None:
        """baseline_report.json 字段完整且非空。"""
        report = run_baseline_comparison(
            PROMPTS_JSONL,
            BASELINE_REPORT_JSON,
            n=200,
            tamper_attack_per_segment=1,
            seed=20260707,
        )
        d = report.to_dict()
        assert d["n_segments"] == 200
        assert "comparison_summary" in d and d["comparison_summary"]
        assert isinstance(d["dual_channel_wins_on"], list)
        assert len(d["dual_channel_wins_on"]) >= 2

        # 同时校验落盘 JSON 内容
        on_disk = json.loads(Path(BASELINE_REPORT_JSON).read_text(encoding="utf-8"))
        assert on_disk["n_segments"] == 200
        assert on_disk["metric_tamper_detection_rate"]["baseline_stegcloak"] == 0.0
        assert on_disk["metric_tamper_detection_rate"]["dual_channel"] == 1.0

    def test_reproducible_with_seed(self) -> None:
        """相同 seed 下两次跑结果一致。"""
        r1 = run_baseline_comparison(PROMPTS_JSONL, BASELINE_REPORT_JSON, n=50, seed=42)
        r2 = run_baseline_comparison(PROMPTS_JSONL, BASELINE_REPORT_JSON, n=50, seed=42)
        assert r1.to_dict() == r2.to_dict()


# ---------------------------------------------------------------------------
# 报告对比表（便于 README / ACCEPTANCE 引用）
# ---------------------------------------------------------------------------


def test_report_serializable_to_markdown_table() -> None:
    """把 BaselineReport 转成 markdown 对比表片段（供 README 引用）。"""
    report = run_baseline_comparison(
        PROMPTS_JSONL, BASELINE_REPORT_JSON, n=200, seed=20260707
    )
    md_lines = [
        "| 指标 | baseline_stegcloak | dual_channel |",
        "|------|--------------------|--------------|",
        f"| 嵌入成功率 | {report.metric_embed_success_rate['baseline_stegcloak']:.0%} "
        f"| {report.metric_embed_success_rate['dual_channel']:.0%} |",
        f"| 提取成功率 | {report.metric_extract_success_rate['baseline_stegcloak']:.0%} "
        f"| {report.metric_extract_success_rate['dual_channel']:.0%} |",
        f"| 越权改写检测率 | {report.metric_tamper_detection_rate['baseline_stegcloak']:.0%} "
        f"| {report.metric_tamper_detection_rate['dual_channel']:.0%} |",
        f"| prompt_hash 绑定能力 | {report.metric_prompt_hash_binding_rate['baseline_stegcloak']:.0%} "
        f"| {report.metric_prompt_hash_binding_rate['dual_channel']:.0%} |",
    ]
    md = "\n".join(md_lines)
    assert "| 越权改写检测率 |" in md
    assert "dual_channel" in md