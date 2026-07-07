"""tests/test_reports_aggregated.py — 验收报告汇总自检。

覆盖维度
========

* **5 份报告文件存在且非空**：baseline / bench_crypto / ocr_survival / tamper / groundtruth
* **ACCEPTANCE.md 由 tools/aggregate_reports.py 生成后存在且非空**
* **ACCEPTANCE.md 必含 5 张表标题 + 验收基线对照表**
* **ACCEPTANCE.md 必含 baseline_report / bench_crypto_report / ocr_survival_report /
  tamper_report / groundtruth_report 五份报告的解读段**
* **ACCEPTANCE.md 数据来源段落列出全部 5 份 JSON 路径**
* **README.md '验收基线'章节存在并引用 ACCEPTANCE.md**
* **tools/aggregate_reports.py 自身可作为模块导入 + CLI 入口可执行**
* **重新生成幂等**：第二次运行不抛异常；ACCEPTANCE.md 内容非空
* **MVP 验收 5 项**：baseline / cross-check / OCR MVP / tamper / groundtruth 全部 ✅
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PROJECT_ROOT / "tools"
DATA_DIR = PROJECT_ROOT / "data"
README = PROJECT_ROOT / "README.md"
ACCEPTANCE = PROJECT_ROOT / "ACCEPTANCE.md"
AGGREGATE = TOOLS_DIR / "aggregate_reports.py"

REQUIRED_REPORTS = [
    ("baseline_report",      DATA_DIR / "baseline_report.json"),
    ("bench_crypto",         DATA_DIR / "bench_crypto.json"),
    ("ocr_survival_report",  DATA_DIR / "ocr_survival_report.json"),
    ("tamper_report",        DATA_DIR / "tamper_report.json"),
    ("groundtruth_report",   DATA_DIR / "groundtruth_report.json"),
]


@pytest.fixture(scope="module")
def aggregate_script() -> Path:
    assert AGGREGATE.exists(), f"missing {AGGREGATE}"
    return AGGREGATE


@pytest.fixture(scope="module")
def acceptance_text() -> str:
    return ACCEPTANCE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def readme_text() -> str:
    return README.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. 5 份 JSON 报告存在且非空
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("label,path", REQUIRED_REPORTS, ids=[r[0] for r in REQUIRED_REPORTS])
def test_report_exists_and_non_empty(label: str, path: Path) -> None:
    assert path.exists(), f"{label} report missing: {path}"
    assert path.stat().st_size > 0, f"{label} report is empty: {path}"


@pytest.mark.parametrize("label,path", REQUIRED_REPORTS, ids=[r[0] for r in REQUIRED_REPORTS])
def test_report_is_valid_json(label: str, path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload, f"{label} JSON payload is empty"


# ---------------------------------------------------------------------------
# 2. ACCEPTANCE.md 由 aggregate_reports.py 生成
# ---------------------------------------------------------------------------
def test_acceptance_md_exists_and_non_empty(acceptance_text: str) -> None:
    assert ACCEPTANCE.exists(), f"ACCEPTANCE.md missing: {ACCEPTANCE}"
    assert len(acceptance_text) > 500, "ACCEPTANCE.md is suspiciously short"


def test_acceptance_md_has_top_header(acceptance_text: str) -> None:
    assert "# ACCEPTANCE · 验收基线汇总" in acceptance_text


def test_acceptance_md_has_baseline_table(acceptance_text: str) -> None:
    assert "表 1 · Baseline 对照：StegCloak 单通道 vs dual-channel" in acceptance_text
    # 4 项指标
    for metric in ("嵌入成功率", "提取成功率", "越权改写检测率", "prompt_hash 绑定能力"):
        assert metric in acceptance_text, f"missing metric: {metric}"


def test_acceptance_md_has_crypto_bench_table(acceptance_text: str) -> None:
    assert "表 2 · Crypto 微基准" in acceptance_text
    for op in ("SM3", "Ed25519 签名", "Ed25519 验签"):
        assert op in acceptance_text, f"missing crypto op: {op}"


def test_acceptance_md_has_ocr_survival_table(acceptance_text: str) -> None:
    assert "表 3 · OCR 打印扫描存活率" in acceptance_text
    assert "300 DPI × skew=0°" in acceptance_text or "300 DPI" in acceptance_text


def test_acceptance_md_has_tamper_table(acceptance_text: str) -> None:
    assert "表 4 · JSONL 审计链 4 类篡改检测" in acceptance_text
    for mode in ("modify_body", "replace_chain_hash", "delete_line", "swap_adjacent_lines"):
        assert mode in acceptance_text, f"missing tamper mode: {mode}"


def test_acceptance_md_has_groundtruth_table(acceptance_text: str) -> None:
    assert "表 5 · 200 段 Ground-truth round-trip" in acceptance_text
    assert "spec.md §5" in acceptance_text


# ---------------------------------------------------------------------------
# 3. 验收基线对照表 — 5 项全部通过
# ---------------------------------------------------------------------------
def test_acceptance_md_overview_all_pass(acceptance_text: str) -> None:
    # 5 项验收，每项一行；末尾 ✅ 至少出现 5 次
    pass_count = acceptance_text.count("✅ 通过")
    assert pass_count >= 5, f"expected ≥ 5 ✅ 通过 in overview, got {pass_count}"


# ---------------------------------------------------------------------------
# 4. ACCEPTANCE.md 数据来源段落列出全部 5 份 JSON
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("label,path", REQUIRED_REPORTS, ids=[r[0] for r in REQUIRED_REPORTS])
def test_acceptance_md_lists_data_sources(acceptance_text: str, label: str, path: Path) -> None:
    rel = path.relative_to(PROJECT_ROOT).as_posix()
    assert rel in acceptance_text, f"ACCEPTANCE.md does not list source: {rel}"


# ---------------------------------------------------------------------------
# 5. README 验收基线章节存在并引用 ACCEPTANCE.md
# ---------------------------------------------------------------------------
def test_readme_has_acceptance_chapter(readme_text: str) -> None:
    assert "## 验收基线" in readme_text, "README.md 缺少 '## 验收基线' 章节"


def test_readme_references_acceptance_md(readme_text: str) -> None:
    assert "ACCEPTANCE.md" in readme_text, "README.md 验收基线章节未引用 ACCEPTANCE.md"


def test_readme_lists_five_tables(readme_text: str) -> None:
    for marker in (
        "表 1 · Baseline",
        "表 2 · Crypto",
        "表 3 · OCR",
        "表 4 · JSONL",
        "表 5 · 200 段 Ground-truth",
    ):
        assert marker in readme_text, f"README.md 缺少 {marker}"


# ---------------------------------------------------------------------------
# 6. tools/aggregate_reports.py 自身可作为模块导入
# ---------------------------------------------------------------------------
def test_aggregate_module_importable() -> None:
    sys.path.insert(0, str(TOOLS_DIR))
    try:
        import aggregate_reports  # type: ignore
    finally:
        sys.path.pop(0)
    for fn_name in (
        "render_baseline",
        "render_bench",
        "render_ocr",
        "render_tamper",
        "render_groundtruth",
        "render_acceptance_md",
        "main",
    ):
        assert hasattr(aggregate_reports, fn_name), f"aggregate_reports missing: {fn_name}"


def test_aggregate_reports_summary_returns_paths() -> None:
    sys.path.insert(0, str(TOOLS_DIR))
    try:
        import aggregate_reports  # type: ignore
        body, summary = aggregate_reports.render_acceptance_md(PROJECT_ROOT)
    finally:
        sys.path.pop(0)
    assert isinstance(body, str) and len(body) > 500
    assert "reports" in summary
    for label in ("baseline", "bench_crypto", "ocr_survival", "tamper", "groundtruth"):
        assert label in summary["reports"], f"summary missing: {label}"


# ---------------------------------------------------------------------------
# 7. CLI 端到端：aggregate_reports.py 重新生成 ACCEPTANCE.md
# ---------------------------------------------------------------------------
def test_cli_aggregate_reports_regenerate(tmp_path: Path, aggregate_script: Path) -> None:
    # 写到 tmp 防止污染项目目录；项目目录的 ACCEPTANCE.md 由测试 #1/#2 校验存在
    out = tmp_path / "ACCEPTANCE.md"
    cmd = [
        sys.executable,
        str(aggregate_script),
        "--project-root",
        str(PROJECT_ROOT),
        "--out",
        str(out),
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=60, cwd=str(PROJECT_ROOT)
    )
    assert proc.returncode == 0, (
        f"aggregate_reports.py failed: rc={proc.returncode}\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert out.exists() and out.stat().st_size > 500, "ACCEPTANCE.md not generated"
    body = out.read_text(encoding="utf-8")
    assert "表 1 · Baseline" in body
    assert "表 5 · 200 段 Ground-truth" in body


# ---------------------------------------------------------------------------
# 8. 幂等：第二次运行不抛异常；内容非空
# ---------------------------------------------------------------------------
def test_aggregate_reports_idempotent(aggregate_script: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(aggregate_script),
            "--project-root",
            str(PROJECT_ROOT),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.returncode == 0, (
        f"idempotent run failed: rc={proc.returncode}\n"
        f"stderr={proc.stderr}"
    )
    assert ACCEPTANCE.exists()
    assert ACCEPTANCE.stat().st_size > 0


# ---------------------------------------------------------------------------
# 9. MVP 验收 — 5 项基线对照全部 ✅（与 ACCEPTANCE.md 对照表一致）
# ---------------------------------------------------------------------------
def test_mvp_overview_marks_all_pass(acceptance_text: str) -> None:
    # 抽取 5 项验收行；每行末尾必须是 ✅ 通过
    overview_match = re.search(
        r"## spec\.md §5 验收基线对照（5 项）(.+?)(?=\n---\n)",
        acceptance_text,
        re.DOTALL,
    )
    assert overview_match, "未找到 '## spec.md §5 验收基线对照（5 项）' 段"
    overview_block = overview_match.group(1)
    rows = [r for r in overview_block.strip().split("\n") if r.startswith("|") and r.count("|") >= 5]
    # 去除表头 + 分隔行
    data_rows = [r for r in rows if not re.match(r"^\|\s*#\s*\|", r) and "---" not in r]
    assert len(data_rows) >= 5, f"expected ≥ 5 data rows in overview, got {len(data_rows)}: {data_rows}"
    for row in data_rows:
        assert "✅ 通过" in row, f"overview row not ✅: {row}"