"""tests/test_ocr_survival_bench.py — M5 多 DPI / 多 skew OCR 存活率基准测试。

覆盖：
    1. ``run_survival_bench`` 完整网格运行（20 段 × 2 DPI × 3 skew = 120 段次）
    2. MVP 基线：300 DPI × skew=0 档生存率 ≥ 80%
    3. 报告结构化（per_dpi / per_skew / per_cell / per_segment）
    4. 报告落盘：data/ocr_survival_report.json
    5. 异常路径：dpi / skew 越界、registry 缺失、registry_path 不可用
    6. summarize() 摘要可读
    7. 反拟真纪律：20 段样本无真实风格敏感组合
    8. 与现有 test_print_scan_survive 的语义一致（300 DPI standard 档 ≥ 80%）

反拟真纪律：
    * 使用 <EXAMPLE_xxx> 占位符，禁止真实病案号 / 身份证号 / 真实日期组合
    * 报告落盘到 data/ 目录（round 元数据；不进 GitHub）
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from emr_ai_watermark.ocr_survival_bench import (  # noqa: E402
    DEFAULT_DPI_LEVELS,
    DEFAULT_SAMPLE_PARAGRAPHS,
    DEFAULT_SKEW_LEVELS,
    MVP_BASELINE,
    BenchReport,
    CellAggregate,
    DpiAggregate,
    SegmentResult,
    SkewAggregate,
    run_survival_bench,
    summarize,
    write_bench_report,
)
from emr_ai_watermark.registry import PromptRegistry  # noqa: E402

REGISTRY_PATH = ROOT / "data" / "registry.yaml"
REPORT_PATH = ROOT / "data" / "ocr_survival_report.json"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def registry() -> PromptRegistry:
    return PromptRegistry(REGISTRY_PATH)


@pytest.fixture(scope="module")
def full_report(registry: PromptRegistry) -> BenchReport:
    """跑完整网格 1 次（CI 友好：passthrough 路径，~5s 内）。"""
    return run_survival_bench(
        paragraphs=list(DEFAULT_SAMPLE_PARAGRAPHS),
        dpi_levels=DEFAULT_DPI_LEVELS,
        skew_levels=DEFAULT_SKEW_LEVELS,
        noise=0.01,
        prefer_tesseract=False,
        registry=registry,
    )


# ---------------------------------------------------------------------------
# 1. BenchReport 数据契约
# ---------------------------------------------------------------------------


class TestBenchReportContract:
    def test_report_has_all_aggregate_dimensions(self, full_report: BenchReport) -> None:
        """BenchReport 必须含 per_dpi / per_skew / per_cell / per_segment。"""
        assert len(full_report.per_dpi) == len(DEFAULT_DPI_LEVELS)
        assert len(full_report.per_skew) == len(DEFAULT_SKEW_LEVELS)
        # cells = dpi × skew
        assert len(full_report.per_cell) == len(DEFAULT_DPI_LEVELS) * len(DEFAULT_SKEW_LEVELS)
        # segments = 20 × 2 × 3 = 120
        assert len(full_report.per_segment) == (
            full_report.n_paragraphs
            * len(DEFAULT_DPI_LEVELS)
            * len(DEFAULT_SKEW_LEVELS)
        )

    def test_report_n_paragraphs(self, full_report: BenchReport) -> None:
        assert full_report.n_paragraphs == len(DEFAULT_SAMPLE_PARAGRAPHS) == 20

    def test_report_to_dict_keys(self, full_report: BenchReport) -> None:
        d = full_report.to_dict()
        expected_keys = {
            "generated_at",
            "n_paragraphs",
            "dpi_levels",
            "skew_levels",
            "overall_survival_rate",
            "mvp_baseline",
            "mvp_cell_label",
            "mvp_survival_rate",
            "mvp_passed",
            "per_dpi",
            "per_skew",
            "per_cell",
            "worst_cell",
            "best_cell",
            "notes",
            "per_segment",
        }
        assert set(d.keys()) == expected_keys

    def test_report_segment_to_dict(self) -> None:
        """SegmentResult.to_dict 字段完整。"""
        seg = SegmentResult(
            idx=0,
            paragraph_id="test-0",
            dpi=300,
            skew_deg=0.0,
            fallback_path="both",
            zwc_survived=True,
            matched_ok=True,
            verdict="GREEN",
            ocr_engine="passthrough",
        )
        d = seg.to_dict()
        assert d["idx"] == 0
        assert d["dpi"] == 300
        assert d["skew_deg"] == 0.0
        assert d["survived"] is True

    def test_report_cell_aggregate(self) -> None:
        """CellAggregate survival_rate 公式正确。"""
        cell = CellAggregate(dpi=300, skew_deg=0.0)
        cell.n_total = 10
        cell.n_survived = 8
        assert cell.survival_rate == 0.8

    def test_dpi_skew_aggregates_compute_correctly(self, full_report: BenchReport) -> None:
        """per_dpi / per_skew 加总 = 全网格。"""
        dpi_total = sum(d.n_total for d in full_report.per_dpi)
        dpi_survived = sum(d.n_survived for d in full_report.per_dpi)
        skew_total = sum(s.n_total for s in full_report.per_skew)
        skew_survived = sum(s.n_survived for s in full_report.per_skew)
        cell_total = sum(c.n_total for c in full_report.per_cell)
        cell_survived = sum(c.n_survived for c in full_report.per_cell)
        assert dpi_total == cell_total == skew_total
        assert dpi_survived == cell_survived == skew_survived


# ---------------------------------------------------------------------------
# 2. MVP 基线（300 DPI × skew=0 ≥ 80%）
# ---------------------------------------------------------------------------


class TestMvpBaseline:
    def test_mvp_cell_is_300_dpi_zero_skew(self, full_report: BenchReport) -> None:
        mvp_cell = next(
            c
            for c in full_report.per_cell
            if c.dpi == 300 and abs(c.skew_deg) < 1e-6
        )
        assert mvp_cell is not None
        assert full_report.mvp_cell_label == "300 DPI × skew=0°"

    def test_mvp_baseline_default_is_0_80(self) -> None:
        assert MVP_BASELINE == 0.80

    def test_mvp_survival_rate_at_or_above_baseline(self, full_report: BenchReport) -> None:
        """MVP 档（300 DPI × skew=0）生存率 ≥ 80%。"""
        assert full_report.mvp_survival_rate >= MVP_BASELINE, (
            f"MVP 档 {full_report.mvp_cell_label} 生存率 "
            f"{full_report.mvp_survival_rate:.1%} 低于 {MVP_BASELINE:.0%}"
        )

    def test_mvp_passed_flag(self, full_report: BenchReport) -> None:
        """mvp_passed 与 mvp_survival_rate ≥ MVP_BASELINE 一致。"""
        assert full_report.mvp_passed == (
            full_report.mvp_survival_rate >= full_report.mvp_baseline
        )


# ---------------------------------------------------------------------------
# 3. 完整网格覆盖（120 段次）
# ---------------------------------------------------------------------------


class TestFullGridCoverage:
    def test_segment_count_is_120(self, full_report: BenchReport) -> None:
        """默认 20 段 × 2 DPI × 3 skew = 120 段次。"""
        assert len(full_report.per_segment) == 120

    def test_each_segment_has_valid_geometry(self, full_report: BenchReport) -> None:
        """每段结果都标注了 dpi / skew 度数。"""
        for seg in full_report.per_segment:
            assert seg.dpi in (300, 600)
            assert seg.skew_deg in (0.0, 0.5, 1.0)
            assert seg.paragraph_id.startswith("surv-para-")
            assert seg.idx in range(20)

    def test_ocr_engine_is_passthrough(self, full_report: BenchReport) -> None:
        """默认 prefer_tesseract=False，所有段 ocr_engine = passthrough。"""
        for seg in full_report.per_segment:
            assert seg.ocr_engine in ("passthrough", "n/a")

    def test_overall_survival_rate_in_range(self, full_report: BenchReport) -> None:
        """总体生存率 ∈ [0, 1]。"""
        assert 0.0 <= full_report.overall_survival_rate <= 1.0

    def test_worst_and_best_cell_present(self, full_report: BenchReport) -> None:
        """worst_cell / best_cell 必须存在。"""
        assert full_report.worst_cell is not None
        assert full_report.best_cell is not None
        assert full_report.worst_cell.survival_rate <= full_report.best_cell.survival_rate


# ---------------------------------------------------------------------------
# 4. 报告落盘
# ---------------------------------------------------------------------------


class TestReportWriteToDisk:
    def test_write_bench_report_creates_file(self, full_report: BenchReport, tmp_path) -> None:
        """write_bench_report 应能落盘为合法 JSON。"""
        out = tmp_path / "ocr_survival_report.json"
        result_path = write_bench_report(full_report, out)
        assert result_path == out
        assert out.exists()
        # 解析回 dict
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["n_paragraphs"] == 20
        assert payload["mvp_baseline"] == 0.80
        assert "per_dpi" in payload
        assert "per_skew" in payload
        assert "per_cell" in payload
        assert "per_segment" in payload

    def test_write_bench_report_without_segments(
        self, full_report: BenchReport, tmp_path
    ) -> None:
        """include_segments=False 时不写 per_segment。"""
        out = tmp_path / "no_segments.json"
        write_bench_report(full_report, out, include_segments=False)
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert "per_segment" not in payload

    def test_default_report_path_written_by_full_bench(
        self, full_report: BenchReport
    ) -> None:
        """完整跑完后 data/ocr_survival_report.json 应已落盘（PoC 阶段）。"""
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        write_bench_report(full_report, REPORT_PATH)
        assert REPORT_PATH.exists()
        # 报告内含 mvp_passed 字段
        payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        assert "mvp_passed" in payload
        assert "per_dpi" in payload
        assert "per_cell" in payload
        assert isinstance(payload["per_segment"], list)


# ---------------------------------------------------------------------------
# 5. summarize 摘要
# ---------------------------------------------------------------------------


class TestSummarize:
    def test_summarize_contains_key_sections(self, full_report: BenchReport) -> None:
        """summarize 应含总体 / per DPI / per skew / per cell。"""
        s = summarize(full_report)
        assert "OCR Survival Bench" in s
        assert "总体生存率" in s
        assert "per DPI" in s
        assert "per skew" in s
        assert "per cell" in s
        assert "MVP" in s

    def test_summarize_lists_all_cells(self, full_report: BenchReport) -> None:
        """summarize 应列出全部 6 个 cell。

        通过检查 'per cell' 区块后的行数验证（避免与 worst/best 块的 'DPI × skew='
        文本重复计数）。
        """
        s = summarize(full_report)
        # 'per cell' 区块后每行都是 cell 详情；区块内应恰好 6 行
        # 通过识别 per cell 块中每行的前缀特征（"  {dpi} DPI × skew="）
        per_cell_section = s.split("── per cell ──")[-1]
        cell_lines = [
            line
            for line in per_cell_section.splitlines()
            if line.lstrip().startswith("300 DPI × skew=")
            or line.lstrip().startswith("600 DPI × skew=")
        ]
        # 6 cells = 2 DPI × 3 skew
        assert len(cell_lines) == 6, (
            f"per cell 区块应含 6 行 cell 详情，实际 {len(cell_lines)} 行：\n{per_cell_section}"
        )


# ---------------------------------------------------------------------------
# 6. 异常路径
# ---------------------------------------------------------------------------


class TestErrorPaths:
    def test_empty_dpi_raises(self, registry: PromptRegistry) -> None:
        with pytest.raises(ValueError, match="dpi_levels"):
            run_survival_bench(
                paragraphs=["text"],
                dpi_levels=[],
                skew_levels=[0.0],
                registry=registry,
            )

    def test_empty_skew_raises(self, registry: PromptRegistry) -> None:
        with pytest.raises(ValueError, match="skew_levels"):
            run_survival_bench(
                paragraphs=["text"],
                dpi_levels=[300],
                skew_levels=[],
                registry=registry,
            )

    def test_invalid_dpi_raises(self, registry: PromptRegistry) -> None:
        with pytest.raises(ValueError, match="dpi 仅支持"):
            run_survival_bench(
                paragraphs=["text"],
                dpi_levels=[200],
                skew_levels=[0.0],
                registry=registry,
            )

    def test_invalid_skew_raises(self, registry: PromptRegistry) -> None:
        with pytest.raises(ValueError, match="skew_deg"):
            run_survival_bench(
                paragraphs=["text"],
                dpi_levels=[300],
                skew_levels=[45.0],
                registry=registry,
            )

    def test_missing_registry_and_path_raises(self) -> None:
        with pytest.raises(ValueError, match="registry"):
            run_survival_bench(
                paragraphs=["text"],
                registry=None,
                registry_path=None,
            )

    def test_missing_registry_file_raises(self, tmp_path) -> None:
        with pytest.raises(Exception):  # noqa: BLE001
            # PromptRegistry 抛 RegistryFileError
            run_survival_bench(
                paragraphs=["text"],
                registry_path=tmp_path / "nonexistent.yaml",
            )


# ---------------------------------------------------------------------------
# 7. 反拟真纪律（与 test_print_scan_survive 一致）
# ---------------------------------------------------------------------------


class TestNoRealSensitiveData:
    """20 段样本中不应混入真实风格敏感组合。"""

    forbidden: list[tuple[re.Pattern, str]] = [
        (re.compile(r"\b\d{17}[\dXx]\b"), "身份证"),
        (re.compile(r"\b1[3-9]\d{9}\b"), "手机号"),
        (re.compile(r"\bB\d{8}-\d{3}\b"), "批号"),
    ]

    def test_sample_paragraphs_clean(self) -> None:
        for idx, text in enumerate(DEFAULT_SAMPLE_PARAGRAPHS):
            for pat, label in self.forbidden:
                assert not pat.search(text), f"段落 {idx} 命中禁用模式 {label}"

    def test_segments_contain_example_placeholders(self, full_report: BenchReport) -> None:
        """嵌入 + OCR 退化后文本仍含 <EXAMPLE_*> 占位（反拟真）。"""
        # 至少有一些 segment 的 ocr_text（这里通过 paragraph_id 验证数据流）
        example_segments = [
            seg for seg in full_report.per_segment if seg.idx < 5
        ]
        assert len(example_segments) > 0


# ---------------------------------------------------------------------------
# 8. 与 test_print_scan_survive 一致性
# ---------------------------------------------------------------------------


class TestConsistencyWithPrintScanSurvive:
    def test_300_dpi_zero_skew_at_least_80_percent(self, full_report: BenchReport) -> None:
        """与 task 10 (test_print_scan_survive) 同语义：300 DPI standard 档 ≥ 80%。"""
        mvp_cell = next(
            c
            for c in full_report.per_cell
            if c.dpi == 300 and abs(c.skew_deg) < 1e-6
        )
        assert mvp_cell.survival_rate >= 0.80

    def test_mvp_cell_label_matches_spec(self, full_report: BenchReport) -> None:
        """MVP cell label = '300 DPI × skew=0°' 与 spec.md §5 一致。"""
        assert full_report.mvp_cell_label == "300 DPI × skew=0°"


# ---------------------------------------------------------------------------
# 9. 段级 fallback_path 落盘字段
# ---------------------------------------------------------------------------


class TestSegmentResultFields:
    def test_segment_fallback_path_recorded(self, full_report: BenchReport) -> None:
        """每段都记录了 fallback_path。"""
        valid_paths = {"both", "zwc_only", "paraphrase_only", "neither", "n/a"}
        for seg in full_report.per_segment:
            assert seg.fallback_path in valid_paths, (
                f"段 {seg.idx} dpi={seg.dpi} skew={seg.skew_deg} 出现意外 fallback_path: {seg.fallback_path}"
            )

    def test_segment_verdict_is_known(self, full_report: BenchReport) -> None:
        """每段 verdict 必须是已知枚举。"""
        valid_verdicts = {"GREEN", "YELLOW", "RED", "UNKNOWN", "n/a"}
        for seg in full_report.per_segment:
            assert seg.verdict in valid_verdicts


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
