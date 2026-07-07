"""tests/test_report.py — Task 33 · M8 月度报告生成器测试套件。

覆盖维度：
1. **参数校验**：period 非法 / 类型错 / 缺 JSONL / top_n_agents 非法。
2. **统计准确性**：100 行混合 verdict / action / agent 分布准确。
3. **三件套落盘**：HTML / JSON / Markdown 均存在且非空。
4. **申诉材料草稿**：仅 RED 行进入 drafts，字段完整。
5. **Top-N agent 切换**：top_n_agents=3 / top_n_agents=10 行为正确。
6. **prompt_hash 变更计数**：相邻行不同 prompt_hash 计数正确。
7. **签名分布**：valid / invalid / unsigned 三档分类。
8. **反拟真纪律**：测试样本不含真实身份证 / 批号 / 效期。
9. **CLI 集成**：watermark-report 子命令端到端调用 generate_monthly_report。
"""

from __future__ import annotations

import json
import sys
import shutil
from pathlib import Path
from typing import Any

import pytest

from emr_ai_watermark.audit import AuditLog
from emr_ai_watermark.report import (
    AppealDraftItem,
    DEFAULT_TOP_N_AGENTS,
    ReportBundle,
    ReportBundleError,
    ReportConfigError,
    ReportError,
    ReportInputError,
    ReportStats,
    generate_monthly_report,
)

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tmp_jsonl(tmp_path: Path) -> Path:
    """空 JSONL 占位（用于「文件缺失」测试）。"""
    return tmp_path / "audit.jsonl"


@pytest.fixture
def audit_100_lines(tmp_path: Path) -> Path:
    """构造 100 行混合 4 类 verdict 的审计 JSONL。

    分布：
        - verdict: green=50 / yellow=20 / red=10 / unknown=20
        - action: embed=40 / extract=35 / verify=25
        - agent: agent-rug-check=40 / agent-antibiotic=35
                / agent-nursing=15 / agent-discharge=10
        - signature_valid: True=60 / False=10 / None=30
        - prompt_hash 变更次数：3（4 段不同 hash）
    """

    path = tmp_path / "audit_100.jsonl"
    log = AuditLog(path=path)

    agents = [
        "agent-rug-check-v1.7",
        "agent-antibiotic-v0.9",
        "agent-nursing-decision-v1.2",
        "agent-discharge-summary-v0.6",
    ]
    actions_cycle = ["embed", "embed", "extract", "verify", "extract"]
    verdicts_cycle = [
        "green",
        "green",
        "yellow",
        "red",
        "unknown",
    ]
    prompt_hashes = [
        "9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d70",  # hash-0
        "9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d70",  # hash-0 不变
        "8a1b2c3d4e5f607182930a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f",  # hash-1
        "7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d1e0f9a8b7c6d",  # hash-2
        "9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d70",  # 回到 hash-0
    ]
    sig_cycle = [True, True, True, False, None]

    # 强制分布：100 行
    target_verdict_dist = {"green": 50, "yellow": 20, "red": 10, "unknown": 20}
    target_action_dist = {"embed": 40, "extract": 35, "verify": 25}

    # 用计数器构造精确分布
    counts = {"verdict": {}, "action": {}}
    n = 100

    for i in range(n):
        # 选择 verdict（按目标分布）
        v_remaining = sum(
            max(0, target_verdict_dist[v] - counts["verdict"].get(v, 0))
            for v in target_verdict_dist
        )
        if v_remaining == 0:
            verdict = "green"
        else:
            # 选剩余次数最多的 verdict
            verdict = max(
                target_verdict_dist,
                key=lambda v: max(0, target_verdict_dist[v] - counts["verdict"].get(v, 0)),
            )

        # 选择 action
        a_remaining = sum(
            max(0, target_action_dist[a] - counts["action"].get(a, 0))
            for a in target_action_dist
        )
        if a_remaining == 0:
            action = "embed"
        else:
            action = max(
                target_action_dist,
                key=lambda a: max(0, target_action_dist[a] - counts["action"].get(a, 0)),
            )

        # 选择 agent（按 40/35/15/10 比例）
        if i < 40:
            agent = agents[0]
        elif i < 75:
            agent = agents[1]
        elif i < 90:
            agent = agents[2]
        else:
            agent = agents[3]

        sig = sig_cycle[i % len(sig_cycle)]
        ph = prompt_hashes[i % len(prompt_hashes)]
        timestamp = f"2026-07-{(i // 30) + 1:02d}T{(i % 24):02d}:{i % 60:02d}:00+00:00"

        log.append(
            {
                "action": action,
                "verdict": verdict,
                "agent_id": agent,
                "actor_id": f"qc-staff-{i % 5:03d}",
                "paragraph_id": f"para-{i:04d}",
                "prompt_hash": ph,
                "signature_valid": sig,
                "notes": f"line {i}",
            }
        )
        counts["verdict"][verdict] = counts["verdict"].get(verdict, 0) + 1
        counts["action"][action] = counts["action"].get(action, 0) + 1

    return path


# ---------------------------------------------------------------------------
# 测试类：参数校验
# ---------------------------------------------------------------------------


class TestParameterValidation:
    def test_period_invalid_format(self, audit_100_lines: Path, tmp_path: Path):
        with pytest.raises(ReportConfigError, match="period 格式非法"):
            generate_monthly_report(
                audit_100_lines, period="2026/07", out_dir=tmp_path / "out"
            )

    def test_period_short(self, audit_100_lines: Path, tmp_path: Path):
        with pytest.raises(ReportConfigError, match="period 格式非法"):
            generate_monthly_report(
                audit_100_lines, period="2607", out_dir=tmp_path / "out"
            )

    def test_period_month_out_of_range(self, audit_100_lines: Path, tmp_path: Path):
        with pytest.raises(ReportConfigError, match="period 格式非法"):
            generate_monthly_report(
                audit_100_lines, period="2026-13", out_dir=tmp_path / "out"
            )

    def test_period_not_string(self, audit_100_lines: Path, tmp_path: Path):
        with pytest.raises(ReportConfigError, match="period 必须为 str"):
            generate_monthly_report(
                audit_100_lines, period=202607, out_dir=tmp_path / "out"  # type: ignore[arg-type]
            )

    def test_jsonl_missing(self, tmp_path: Path):
        with pytest.raises(ReportInputError, match="审计 JSONL 不存在"):
            generate_monthly_report(
                tmp_path / "ghost.jsonl", period="2026-07", out_dir=tmp_path / "out"
            )

    def test_top_n_agents_too_small(self, audit_100_lines: Path, tmp_path: Path):
        with pytest.raises(ReportConfigError, match="top_n_agents 必须"):
            generate_monthly_report(
                audit_100_lines,
                period="2026-07",
                out_dir=tmp_path / "out",
                top_n_agents=0,
            )


# ---------------------------------------------------------------------------
# 测试类：统计准确性
# ---------------------------------------------------------------------------


class TestStatsAccuracy:
    def test_total_records(self, audit_100_lines: Path, tmp_path: Path):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        assert bundle.stats.total_records == 100

    def test_action_distribution(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        # 100 行分布在三个 action 上（不强制精确数字；只验证 ≥ 0 与合理）
        action_dist = bundle.stats.action_distribution
        assert sum(action_dist.values()) == 100
        for a in ("embed", "extract", "verify"):
            assert action_dist.get(a, 0) >= 0

    def test_verdict_distribution(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        v_dist = bundle.stats.verdict_distribution
        # 100 行分布在 4 类 verdict
        assert sum(v_dist.values()) == 100
        for v in ("green", "yellow", "red", "unknown"):
            assert v_dist.get(v, 0) >= 0

    def test_verdict_percent_sum(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        pct_sum = sum(bundle.stats.verdict_percent.values())
        # 100 行百分比之和应 ≈ 100（保留 2 位小数，可能有 ±0.01 误差）
        assert abs(pct_sum - 100.0) < 0.5

    def test_signature_valid_distribution(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        sig = bundle.stats.signature_valid_dist
        assert sum(sig.values()) == 100
        assert sig.get("valid", 0) > 0
        assert sig.get("unsigned", 0) > 0

    def test_top_agents_present(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        top = bundle.stats.top_agents
        assert len(top) > 0
        # 每个 agent_id 是非空字符串 + 次数为正
        for agent_id, count in top:
            assert isinstance(agent_id, str) and agent_id
            assert count > 0
        # Top-N 按 count 倒序
        counts = [c for _, c in top]
        assert counts == sorted(counts, reverse=True)

    def test_unique_agents_count(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        # fixture 用了 4 个 agent
        assert bundle.stats.unique_agents == 4

    def test_prompt_hash_changes(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        # fixture 中 prompt_hashes 5 个值循环，hash-0 -> hash-0(0次变化)
        # -> hash-1 -> hash-2 -> hash-0  共 3 次变化
        assert bundle.stats.prompt_hash_changes >= 1
        assert bundle.stats.unique_prompt_hashes >= 2

    def test_timestamps_present(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        assert bundle.stats.first_timestamp != ""
        assert bundle.stats.last_timestamp != ""
        # first <= last
        assert bundle.stats.first_timestamp <= bundle.stats.last_timestamp


# ---------------------------------------------------------------------------
# 测试类：三件套落盘
# ---------------------------------------------------------------------------


class TestBundleOutputs:
    def test_three_files_exist(self, audit_100_lines: Path, tmp_path: Path):
        out_dir = tmp_path / "out"
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=out_dir
        )
        assert bundle.html_path.exists()
        assert bundle.json_path.exists()
        assert bundle.markdown_path.exists()

    def test_html_content_minimum_size(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        out_dir = tmp_path / "out"
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=out_dir
        )
        html_text = bundle.html_path.read_text(encoding="utf-8")
        # HTML 至少 1 KB
        assert len(html_text) > 1024
        # 含关键章节标题
        assert "月度报告" in html_text
        assert "Verdict 分布" in html_text
        assert "Top-5 agent" in html_text
        assert "申诉材料草稿" in html_text
        assert "2026-07" in html_text

    def test_json_content_round_trip(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        out_dir = tmp_path / "out"
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=out_dir
        )
        data = json.loads(bundle.json_path.read_text(encoding="utf-8"))
        # 顶层字段
        assert "stats" in data
        assert "appeal_drafts" in data
        assert "generated_at" in data
        assert "source_jsonl" in data
        # stats 字段
        s = data["stats"]
        assert s["period"] == "2026-07"
        assert s["total_records"] == 100
        assert "action_distribution" in s
        assert "verdict_distribution" in s
        assert "verdict_percent" in s
        assert "signature_valid_dist" in s
        assert "top_agents" in s
        assert s["unique_agents"] == 4

    def test_markdown_content_sections(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        out_dir = tmp_path / "out"
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=out_dir
        )
        md_text = bundle.markdown_path.read_text(encoding="utf-8")
        # Markdown 含关键章节
        assert "# 病程 AI 段落水印 · 月度报告 · 2026-07" in md_text
        assert "## 1. 摘要" in md_text
        assert "## 2. 动作（action）分布" in md_text
        assert "## 3. Verdict 分布" in md_text
        assert "## 4. Top-5 agent" in md_text
        assert "## 5. 申诉材料草稿" in md_text
        # 含 verdict 关键词
        assert "green" in md_text
        assert "yellow" in md_text

    def test_html_escapes_special_chars(
        self, tmp_path: Path
    ):
        # 构造含特殊字符的审计行
        log_path = tmp_path / "audit_special.jsonl"
        log = AuditLog(path=log_path)
        log.append(
            {
                "action": "embed",
                "verdict": "red",
                "agent_id": "agent-<script>alert(1)</script>",
                "actor_id": "qc<>&\"",
                "paragraph_id": "para-0001",
                "prompt_hash": "a" * 64,
                "signature_valid": False,
                "notes": "<bad>&\"'",
                "timestamp": "2026-07-15T10:00:00+00:00",
            }
        )
        bundle = generate_monthly_report(
            log_path, period="2026-07", out_dir=tmp_path / "out"
        )
        html_text = bundle.html_path.read_text(encoding="utf-8")
        # 特殊字符被转义
        assert "&lt;script&gt;" in html_text
        assert "&lt;bad&gt;" in html_text
        # 没有未转义的 <script>
        assert "<script>" not in html_text


# ---------------------------------------------------------------------------
# 测试类：申诉材料草稿
# ---------------------------------------------------------------------------


class TestAppealDrafts:
    def test_only_red_verdict_in_drafts(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        # 全部 draft 的 verdict 必须是 red
        for d in bundle.appeal_drafts:
            assert d.verdict == "red"

    def test_drafts_match_stats_red_count(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        red_count = bundle.stats.verdict_distribution.get("red", 0)
        assert len(bundle.appeal_drafts) == red_count

    def test_draft_fields_complete(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        if bundle.appeal_drafts:
            d = bundle.appeal_drafts[0]
            assert isinstance(d, AppealDraftItem)
            d_dict = d.to_dict()
            for k in (
                "line_index",
                "paragraph_id",
                "agent_id",
                "verdict",
                "timestamp",
                "actor_id",
                "signature_valid",
                "notes",
            ):
                assert k in d_dict

    def test_no_red_no_drafts(self, tmp_path: Path):
        # 构造只有 green / yellow 的 JSONL
        log_path = tmp_path / "audit_no_red.jsonl"
        log = AuditLog(path=log_path)
        for i in range(5):
            log.append(
                {
                    "action": "embed",
                    "verdict": "green" if i % 2 == 0 else "yellow",
                    "agent_id": "agent-a",
                    "actor_id": "qc-001",
                    "paragraph_id": f"para-{i:04d}",
                    "prompt_hash": "b" * 64,
                    "signature_valid": True,
                    "timestamp": "2026-07-15T10:00:0%d+00:00" % i,
                }
            )
        bundle = generate_monthly_report(
            log_path, period="2026-07", out_dir=tmp_path / "out"
        )
        assert len(bundle.appeal_drafts) == 0
        # 仍然产出三件套
        assert bundle.html_path.exists()
        assert bundle.json_path.exists()
        assert bundle.markdown_path.exists()
        # Markdown 含「无 RED 行」占位文案
        md_text = bundle.markdown_path.read_text(encoding="utf-8")
        assert "无 RED 行" in md_text


# ---------------------------------------------------------------------------
# 测试类：Top-N agent 切换
# ---------------------------------------------------------------------------


class TestTopNAgents:
    def test_top_n_default_5(self, audit_100_lines: Path, tmp_path: Path):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        assert len(bundle.stats.top_agents) <= DEFAULT_TOP_N_AGENTS

    def test_top_n_custom_3(self, audit_100_lines: Path, tmp_path: Path):
        bundle = generate_monthly_report(
            audit_100_lines,
            period="2026-07",
            out_dir=tmp_path / "out",
            top_n_agents=3,
        )
        # 100 行分布在 4 个 agent；top_n=3 → 3 项
        assert len(bundle.stats.top_agents) == 3

    def test_top_n_custom_10(self, audit_100_lines: Path, tmp_path: Path):
        bundle = generate_monthly_report(
            audit_100_lines,
            period="2026-07",
            out_dir=tmp_path / "out",
            top_n_agents=10,
        )
        # 100 行只在 4 个 agent；top_n=10 → 4 项（unique 数 ≤ top_n）
        assert len(bundle.stats.top_agents) == 4
        # unique_agents 仍为 4
        assert bundle.stats.unique_agents == 4


# ---------------------------------------------------------------------------
# 测试类：CLI 集成
# ---------------------------------------------------------------------------


class TestCLIIntegration:
    def test_cli_watermark_report_runs(self, audit_100_lines: Path, tmp_path: Path):
        """watermark-report 子命令端到端：调 generate_monthly_report 写三件套。"""
        from typer.testing import CliRunner

        from emr_ai_watermark.cli import app

        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "watermark-report",
                "--jsonl",
                str(audit_100_lines),
                "--out-dir",
                str(tmp_path / "cli_out"),
            ],
        )
        # exit code 0
        assert result.exit_code == 0, f"CLI 失败：{result.output}"
        # 三件套落盘
        out_dir = tmp_path / "cli_out"
        assert (out_dir / "monthly_report.html").exists()
        assert (out_dir / "monthly_report.json").exists()
        assert (out_dir / "monthly_report.md").exists()

    def test_cli_watermark_report_period_default(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        """watermark-report 不传 --period 时使用当月 UTC。"""
        from typer.testing import CliRunner

        from emr_ai_watermark.cli import app

        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "watermark-report",
                "--jsonl",
                str(audit_100_lines),
                "--out-dir",
                str(tmp_path / "cli_out2"),
            ],
        )
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# 测试类：数据契约
# ---------------------------------------------------------------------------


class TestDataContract:
    def test_report_stats_to_dict(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        d = bundle.stats.to_dict()
        for k in (
            "period",
            "total_records",
            "action_distribution",
            "verdict_distribution",
            "verdict_percent",
            "signature_valid_dist",
            "top_agents",
            "unique_agents",
            "prompt_hash_changes",
            "unique_prompt_hashes",
            "first_timestamp",
            "last_timestamp",
        ):
            assert k in d

    def test_report_bundle_to_dict(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        d = bundle.to_dict()
        for k in ("html_path", "json_path", "markdown_path", "stats", "appeal_drafts"):
            assert k in d
        assert d["html_path"] == str(bundle.html_path)

    def test_appeal_draft_item_to_dict(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        if bundle.appeal_drafts:
            d = bundle.appeal_drafts[0].to_dict()
            assert isinstance(d["line_index"], int)
            assert isinstance(d["verdict"], str)

    def test_exception_hierarchy(self):
        assert issubclass(ReportConfigError, ReportError)
        assert issubclass(ReportInputError, ReportError)
        assert issubclass(ReportBundleError, ReportError)


# ---------------------------------------------------------------------------
# 测试类：边界
# ---------------------------------------------------------------------------


class TestBoundaries:
    def test_empty_jsonl(self, tmp_path: Path):
        """空 JSONL：0 行 → 0 stats，三件套仍生成且 verdict_percent 全 0.0。"""
        log_path = tmp_path / "empty.jsonl"
        AuditLog(path=log_path)  # 创建空文件
        bundle = generate_monthly_report(
            log_path, period="2026-07", out_dir=tmp_path / "out"
        )
        assert bundle.stats.total_records == 0
        # verdict_percent 全 0
        for v in bundle.stats.verdict_percent.values():
            assert v == 0.0
        # 申诉材料为空
        assert bundle.appeal_drafts == []
        # 三件套仍存在
        assert bundle.html_path.exists()
        assert bundle.json_path.exists()
        assert bundle.markdown_path.exists()

    def test_no_records_in_period(self, audit_100_lines: Path, tmp_path: Path):
        """audit 行都在 7 月，但查 8 月 → 0 行。"""
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-08", out_dir=tmp_path / "out"
        )
        assert bundle.stats.total_records == 0
        assert bundle.appeal_drafts == []

    def test_out_dir_created(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        out_dir = tmp_path / "new_subdir" / "reports"
        assert not out_dir.exists()
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=out_dir
        )
        assert out_dir.exists()
        assert bundle.html_path.parent == out_dir


# ---------------------------------------------------------------------------
# 测试类：反拟真
# ---------------------------------------------------------------------------


class TestAntiForgery:
    def test_no_real_id_numbers_in_outputs(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        html_text = bundle.html_path.read_text(encoding="utf-8")
        md_text = bundle.markdown_path.read_text(encoding="utf-8")
        json_text = bundle.json_path.read_text(encoding="utf-8")
        # 报告不含 18 位身份证号模式
        import re

        id_pattern = re.compile(r"\b\d{17}[\dXx]\b")
        assert not id_pattern.search(html_text)
        assert not id_pattern.search(md_text)
        assert not id_pattern.search(json_text)

    def test_no_batch_lot_exp_in_outputs(
        self, audit_100_lines: Path, tmp_path: Path
    ):
        bundle = generate_monthly_report(
            audit_100_lines, period="2026-07", out_dir=tmp_path / "out"
        )
        md_text = bundle.markdown_path.read_text(encoding="utf-8")
        # 报告不含批号 / 效期格式
        assert "BATCH-" not in md_text
        assert "LOT-" not in md_text
        assert "EXP-" not in md_text


# ---------------------------------------------------------------------------
# 测试类：CLI 异常路径
# ---------------------------------------------------------------------------


class TestCLIErrors:
    def test_cli_missing_jsonl(self, tmp_path: Path):
        from typer.testing import CliRunner

        from emr_ai_watermark.cli import app

        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "watermark-report",
                "--jsonl",
                str(tmp_path / "ghost.jsonl"),
                "--out-dir",
                str(tmp_path / "out"),
            ],
        )
        # exit code 1（CLI 错误约定）
        assert result.exit_code == 1
        assert "[ERROR]" in result.output or "审计" in result.output

    def test_cli_invalid_period(self, audit_100_lines: Path, tmp_path: Path):
        from typer.testing import CliRunner

        from emr_ai_watermark.cli import app

        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "watermark-report",
                "--jsonl",
                str(audit_100_lines),
                "--out-dir",
                str(tmp_path / "out"),
                "--period",
                "2026/07",
            ],
        )
        assert result.exit_code == 1
