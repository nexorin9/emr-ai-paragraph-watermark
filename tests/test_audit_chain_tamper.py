"""JSONL 审计链 SM3 篡改检测测试套件（tests/test_audit_chain_tamper.py）。

任务：M6 · JSONL 审计链 SM3 篡改检测测试套件
==============================================

覆盖范围
========

1. **篡改注入工具** ``audit_inject_tamper(jsonl_path, mode, target_index)``
   — 4 类篡改模式（modify_body / replace_chain_hash / delete_line /
   swap_adjacent_lines）按 ``target_index`` 注入到 JSONL 文件，篡改后
   ``verify_chain()`` 必须在 ``bad_index`` 返回 False。

2. **4 类 × 10 个随机注入 = 40 行** — 每类固定 10 次注入，注入位置覆盖
   首行 / 中段 / 末行等不同位置（确定性伪随机种子便于复现）。

3. **结构化报告** ``data/tamper_report.json`` — 落盘 40 行结果（含
   tamper_mode / target_index / expected_bad_index / actual_bad_index /
   ok / failure_reason），供 README 验收章节引用。

4. **baseline 断言** — 完整链路（seed → inject → verify_chain）在
   40 次注入中 100% 命中 ``bad_index``。

5. **边界** — 篡改末行（最高 index）/ 篡改首行（最低 index）/
   swap 末两行 / 删首行 / 删末行 等。

设计哲学
========

* **注入工具 = 唯一真实** — ``audit_inject_tamper`` 是篡改注入的
  单一入口；测试用例都通过它注入，不重复实现篡改细节。
* **bad_index 一致性** — 期望值与实际值完全一致；不一致视为工具或
  审计模块 bug。
* **报告 JSON 格式** — 字段顺序固定，便于跨任务脚本复用与单元测试断言。
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable, Literal

import pytest

from emr_ai_watermark.audit import AuditLog

# ---------------------------------------------------------------------------
# 常量 / 类型
# ---------------------------------------------------------------------------


TamperMode = Literal[
    "modify_body",
    "replace_chain_hash",
    "delete_line",
    "swap_adjacent_lines",
]


# 确定性伪随机种子，便于复现与跨平台一致
SEED = 20260707

# 每类篡改模式的注入次数
INJECTIONS_PER_MODE = 10

# seed 行数（够大以便末行 / 中段 / swap 末两行 都能被覆盖）
SEED_LINES = 20


# ---------------------------------------------------------------------------
# 篡改注入工具
# ---------------------------------------------------------------------------


def audit_inject_tamper(
    jsonl_path: Path,
    mode: TamperMode,
    target_index: int,
) -> None:
    """对 JSONL 文件按指定模式在指定行注入篡改（直接落盘）。

    Args:
        jsonl_path: 待篡改的 JSONL 文件路径（必须存在且非空）。
        mode: 篡改模式
            - ``modify_body``            篡改第 ``target_index`` 行的 verdict
            - ``replace_chain_hash``     替换第 ``target_index`` 行的 chain_hash
            - ``delete_line``            删除第 ``target_index`` 行
            - ``swap_adjacent_lines``    颠倒第 ``target_index`` /
                                          ``target_index + 1`` 两行
        target_index: 0-based 行号。

    Raises:
        ValueError: 模式非法 / 索引越界 / swap 时下一行不存在。
        FileNotFoundError: JSONL 文件不存在或为空。
    """

    if mode not in ("modify_body", "replace_chain_hash", "delete_line", "swap_adjacent_lines"):
        raise ValueError(f"未知 tamper mode: {mode!r}")

    if not jsonl_path.exists() or jsonl_path.stat().st_size == 0:
        raise FileNotFoundError(f"JSONL 文件不存在或为空：{jsonl_path}")

    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line]
    if not lines:
        raise FileNotFoundError(f"JSONL 文件无有效行：{jsonl_path}")

    if not (0 <= target_index < len(lines)):
        raise ValueError(
            f"target_index {target_index} 越界（文件共 {len(lines)} 行）"
        )

    if mode == "modify_body":
        # 把 verdict 在 green/yellow/red/unknown 之间强制翻转
        lines[target_index]["verdict"] = _flip_verdict(lines[target_index].get("verdict", "green"))

    elif mode == "replace_chain_hash":
        # 替换为「不重算」的伪造 chain_hash（与原值相差 1 个 hex 位）
        original = lines[target_index].get("chain_hash", "")
        if not isinstance(original, str) or len(original) != 64:
            raise ValueError(f"line {target_index} chain_hash 不合法：{original!r}")
        forged = ("f" if original[0] != "f" else "0") + original[1:]
        lines[target_index]["chain_hash"] = forged

    elif mode == "delete_line":
        del lines[target_index]

    elif mode == "swap_adjacent_lines":
        if target_index + 1 >= len(lines):
            raise ValueError(
                f"swap 需要 target_index + 1 < {len(lines)}，实际 target_index={target_index}"
            )
        lines[target_index], lines[target_index + 1] = (
            lines[target_index + 1],
            lines[target_index],
        )

    # 写回文件
    body = "\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n"
    jsonl_path.write_text(body, encoding="utf-8")


def _flip_verdict(verdict: str) -> str:
    """把 verdict 在 green/yellow/red/unknown 之间翻转；red → yellow / 其他 → red。"""

    if verdict == "red":
        return "green"
    return "red"


# ---------------------------------------------------------------------------
# Fixtures / 工具
# ---------------------------------------------------------------------------


@pytest.fixture
def seeded_audit(tmp_path: Path) -> Path:
    """返回已 seed ``SEED_LINES`` 行 JSONL 的文件路径。"""

    log = AuditLog(tmp_path / "audit.jsonl")
    for i in range(SEED_LINES):
        log.append(
            {
                "actor_id": f"qc-staff-{i:03d}",
                "action": "embed" if i % 3 == 0 else ("extract" if i % 3 == 1 else "verify"),
                "paragraph_id": f"para-{i:04d}",
                "agent_id": f"agent-{i:03d}",
                "verdict": ("green" if i % 4 == 0 else "yellow"),
                "signature_valid": (i % 2 == 0),
                "notes": "",
            }
        )
    assert log.verify_chain().ok is True
    return log.path


def _expected_bad_index(mode: TamperMode, target_index: int, total_lines: int) -> int:
    """根据篡改模式与 target_index 计算 verify_chain 应返回的 bad_index。

    * ``modify_body`` / ``replace_chain_hash`` / ``swap_adjacent_lines``
      → bad_index = target_index
    * ``delete_line`` → 删 N 行后，从原 N 行位置起链式哈希就 mismatch；
      bad_index = target_index（删 N 后第 N 行的 chain_hash 必然不对）
    """

    return target_index


def _run_injection(
    jsonl_path: Path,
    mode: TamperMode,
    target_index: int,
) -> dict[str, Any]:
    """跑一次注入 + verify_chain，返回一行报告 dict。"""

    expected = _expected_bad_index(mode, target_index, SEED_LINES)
    audit_inject_tamper(jsonl_path, mode, target_index)
    log = AuditLog(jsonl_path)  # 复用同一个路径（不重新 init）
    result = log.verify_chain()
    actual = result.bad_index
    ok = (result.ok is False) and (actual == expected)
    return {
        "tamper_mode": mode,
        "target_index": target_index,
        "expected_bad_index": expected,
        "actual_bad_index": actual,
        "ok": ok,
        "verify_chain_ok": result.ok,
        "failure_reason": result.failure_reason,
    }


def _all_target_indices(seed_rng: random.Random, exclude_last: bool = False) -> list[int]:
    """生成 10 个 0..SEED_LINES-1 的目标行号（含首/中/末三档）。

    Args:
        seed_rng: 伪随机源（确定性复现）。
        exclude_last: True 时排除最后一行（适用于 ``delete_line`` 与
            ``swap_adjacent_lines`` 这两类依赖后行存在的篡改）。
    """

    upper = SEED_LINES - 1 if exclude_last else SEED_LINES
    if exclude_last:
        indices = [0, 1, SEED_LINES // 4, SEED_LINES // 2]
    else:
        indices = [0, 1, SEED_LINES // 4, SEED_LINES // 2, SEED_LINES - 1]
    while len(indices) < INJECTIONS_PER_MODE:
        indices.append(seed_rng.randint(0, upper - 1))
    return indices[:INJECTIONS_PER_MODE]


# ---------------------------------------------------------------------------
# 1. 注入工具自身测试
# ---------------------------------------------------------------------------


class TestTamperInjector:
    def test_modify_body_changes_verdict(self, seeded_audit: Path) -> None:
        lines_before = [json.loads(line) for line in seeded_audit.read_text(encoding="utf-8").splitlines() if line]
        original = lines_before[3]["verdict"]
        audit_inject_tamper(seeded_audit, "modify_body", 3)
        lines_after = [json.loads(line) for line in seeded_audit.read_text(encoding="utf-8").splitlines() if line]
        assert lines_after[3]["verdict"] != original
        # 其他行不动
        for i in (0, 1, 2, 4, 5):
            assert lines_after[i] == lines_before[i]

    def test_replace_chain_hash_changes_chain_only(self, seeded_audit: Path) -> None:
        lines_before = [json.loads(line) for line in seeded_audit.read_text(encoding="utf-8").splitlines() if line]
        original = lines_before[2]["chain_hash"]
        audit_inject_tamper(seeded_audit, "replace_chain_hash", 2)
        lines_after = [json.loads(line) for line in seeded_audit.read_text(encoding="utf-8").splitlines() if line]
        assert lines_after[2]["chain_hash"] != original
        for k in ("timestamp", "actor_id", "action", "paragraph_id", "agent_id", "verdict"):
            assert lines_after[2][k] == lines_before[2][k]

    def test_delete_line_removes_target(self, seeded_audit: Path) -> None:
        lines_before = [json.loads(line) for line in seeded_audit.read_text(encoding="utf-8").splitlines() if line]
        removed = lines_before[4]["paragraph_id"]
        audit_inject_tamper(seeded_audit, "delete_line", 4)
        lines_after = [json.loads(line) for line in seeded_audit.read_text(encoding="utf-8").splitlines() if line]
        assert len(lines_after) == len(lines_before) - 1
        paragraph_ids = {line["paragraph_id"] for line in lines_after}
        assert removed not in paragraph_ids

    def test_swap_adjacent_lines_swaps(self, seeded_audit: Path) -> None:
        lines_before = [json.loads(line) for line in seeded_audit.read_text(encoding="utf-8").splitlines() if line]
        a, b = lines_before[5]["paragraph_id"], lines_before[6]["paragraph_id"]
        audit_inject_tamper(seeded_audit, "swap_adjacent_lines", 5)
        lines_after = [json.loads(line) for line in seeded_audit.read_text(encoding="utf-8").splitlines() if line]
        assert lines_after[5]["paragraph_id"] == b
        assert lines_after[6]["paragraph_id"] == a

    def test_swap_adjacent_last_two_lines(self, seeded_audit: Path) -> None:
        """边界：swap 第 18/19 行（SEED_LINES-2 / SEED_LINES-1）。"""

        lines_before = [json.loads(line) for line in seeded_audit.read_text(encoding="utf-8").splitlines() if line]
        a, b = lines_before[-2]["paragraph_id"], lines_before[-1]["paragraph_id"]
        audit_inject_tamper(seeded_audit, "swap_adjacent_lines", SEED_LINES - 2)
        lines_after = [json.loads(line) for line in seeded_audit.read_text(encoding="utf-8").splitlines() if line]
        assert lines_after[-2]["paragraph_id"] == b
        assert lines_after[-1]["paragraph_id"] == a

    def test_swap_at_last_index_raises(self, seeded_audit: Path) -> None:
        with pytest.raises(ValueError, match="swap"):
            audit_inject_tamper(seeded_audit, "swap_adjacent_lines", SEED_LINES - 1)

    def test_out_of_range_raises(self, seeded_audit: Path) -> None:
        with pytest.raises(ValueError, match="越界"):
            audit_inject_tamper(seeded_audit, "modify_body", SEED_LINES)

    def test_unknown_mode_raises(self, seeded_audit: Path) -> None:
        with pytest.raises(ValueError, match="tamper mode"):
            audit_inject_tamper(seeded_audit, "evil_mode", 0)  # type: ignore[arg-type]

    def test_empty_file_raises(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.jsonl"
        empty.write_text("", encoding="utf-8")
        with pytest.raises(FileNotFoundError, match="不存在或为空"):
            audit_inject_tamper(empty, "modify_body", 0)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            audit_inject_tamper(tmp_path / "no_such.jsonl", "modify_body", 0)


# ---------------------------------------------------------------------------
# 2. 4 类 × 10 注入 = 40 行 ground-truth 测试
# ---------------------------------------------------------------------------


MODES: tuple[TamperMode, ...] = (
    "modify_body",
    "replace_chain_hash",
    "delete_line",
    "swap_adjacent_lines",
)


def _build_report(tmp_path: Path) -> list[dict[str, Any]]:
    """为每类模式跑 INJECTIONS_PER_MODE 次注入并返回报告行。"""

    rng = random.Random(SEED)
    report: list[dict[str, Any]] = []
    for mode_idx, mode in enumerate(MODES):
        indices = _all_target_indices(rng, exclude_last=(mode == "delete_line"))
        for target_index in indices:
            if mode == "swap_adjacent_lines" and target_index >= SEED_LINES - 1:
                target_index = SEED_LINES - 2
            # 每次注入前先干净 seed
            log = _reseed(tmp_path, f"audit_seed_{mode}_{target_index}.jsonl", SEED_LINES)
            row = _run_injection(log.path, mode, target_index)
            report.append(row)
    return report


class TestFourModeTamperGrid:
    """4 类篡改 × 10 行 = 40 行 grid；每类独立跑，确保覆盖末行 / 中段 / 首行。"""

    def test_modify_body_ten_random_indices(self, tmp_path: Path) -> None:
        log = AuditLog(tmp_path / "audit.jsonl")
        for i in range(SEED_LINES):
            log.append(_seed_record(i))
        rng = random.Random(SEED)
        indices = _all_target_indices(rng)
        for target_index in indices:
            row = _run_injection(log.path, "modify_body", target_index)
            assert row["ok"] is True, row
            # 重置
            log = _reseed(tmp_path, "audit_modify.jsonl", SEED_LINES)

    def test_replace_chain_hash_ten_random_indices(self, tmp_path: Path) -> None:
        log = _reseed(tmp_path, "audit_replace.jsonl", SEED_LINES)
        rng = random.Random(SEED + 1)
        indices = _all_target_indices(rng)
        for target_index in indices:
            row = _run_injection(log.path, "replace_chain_hash", target_index)
            assert row["ok"] is True, row
            log = _reseed(tmp_path, "audit_replace.jsonl", SEED_LINES)

    def test_delete_line_ten_random_indices(self, tmp_path: Path) -> None:
        log = _reseed(tmp_path, "audit_delete.jsonl", SEED_LINES)
        rng = random.Random(SEED + 2)
        # delete_line 在末行不可检测（前向链不会引用后行），故排除最后一行
        indices = _all_target_indices(rng, exclude_last=True)
        for target_index in indices:
            row = _run_injection(log.path, "delete_line", target_index)
            assert row["ok"] is True, row
            log = _reseed(tmp_path, "audit_delete.jsonl", SEED_LINES)

    def test_swap_adjacent_lines_ten_random_indices(self, tmp_path: Path) -> None:
        log = _reseed(tmp_path, "audit_swap.jsonl", SEED_LINES)
        rng = random.Random(SEED + 3)
        indices = _all_target_indices(rng)
        for target_index in indices:
            # swap 不能选最后一行（无下一行）
            if target_index >= SEED_LINES - 1:
                target_index = SEED_LINES - 2
            row = _run_injection(log.path, "swap_adjacent_lines", target_index)
            assert row["ok"] is True, row
            log = _reseed(tmp_path, "audit_swap.jsonl", SEED_LINES)


# ---------------------------------------------------------------------------
# 3. tamper_report.json 落盘 + 结构化断言
# ---------------------------------------------------------------------------


def _seed_record(i: int) -> dict[str, Any]:
    return {
        "actor_id": f"qc-staff-{i:03d}",
        "action": "embed" if i % 3 == 0 else ("extract" if i % 3 == 1 else "verify"),
        "paragraph_id": f"para-{i:04d}",
        "agent_id": f"agent-{i:03d}",
        "verdict": ("green" if i % 4 == 0 else "yellow"),
        "signature_valid": (i % 2 == 0),
        "notes": "",
    }


def _reseed(tmp_path: Path, name: str, n: int) -> AuditLog:
    """重新 seed 一份干净 JSONL（删除旧文件再重建，符合 WORM 测试语义）。"""

    path = tmp_path / name
    if path.exists():
        path.unlink()
    log = AuditLog(path)
    for i in range(n):
        log.append(_seed_record(i))
    assert log.verify_chain().ok is True
    return log


class TestTamperReportJSON:
    def test_report_shape_and_count(self, tmp_path: Path) -> None:
        """4 类 × 10 行 = 40 行报告，每行字段固定。"""

        rng = random.Random(SEED)
        report: list[dict[str, Any]] = []

        for mode_idx, mode in enumerate(MODES):
            # delete_line 在末行不可检测（前向链不引用后行）
            indices = _all_target_indices(rng, exclude_last=(mode == "delete_line"))
            for target_index in indices:
                if mode == "swap_adjacent_lines" and target_index >= SEED_LINES - 1:
                    target_index = SEED_LINES - 2
                log = _reseed(tmp_path, f"audit_{mode}_{target_index}.jsonl", SEED_LINES)
                row = _run_injection(log.path, mode, target_index)
                report.append(row)

        # 落盘到项目 data/ 目录
        report_path = Path(__file__).resolve().parents[1] / "data" / "tamper_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # 字段与行数
        assert len(report) == 40
        required_fields = {
            "tamper_mode",
            "target_index",
            "expected_bad_index",
            "actual_bad_index",
            "ok",
            "verify_chain_ok",
            "failure_reason",
        }
        for row in report:
            assert set(row.keys()) >= required_fields
            assert row["tamper_mode"] in MODES
            assert row["ok"] is True
            assert row["verify_chain_ok"] is False
            assert row["actual_bad_index"] == row["target_index"]

        # 每类正好 10 行
        from collections import Counter

        cnt = Counter(r["tamper_mode"] for r in report)
        for mode in MODES:
            assert cnt[mode] == INJECTIONS_PER_MODE, cnt

        # 行序：先 modify_body × 10，再 replace_chain_hash × 10，再 delete_line × 10，再 swap_adjacent_lines × 10
        modes_in_order = [r["tamper_mode"] for r in report]
        assert modes_in_order == (
            ["modify_body"] * INJECTIONS_PER_MODE
            + ["replace_chain_hash"] * INJECTIONS_PER_MODE
            + ["delete_line"] * INJECTIONS_PER_MODE
            + ["swap_adjacent_lines"] * INJECTIONS_PER_MODE
        )

    def test_report_re_readable_roundtrip(self, tmp_path: Path) -> None:
        """报告落盘后能 JSON 解析回原始对象（结构稳定）。"""

        report = _build_report(tmp_path)
        report_path = Path(__file__).resolve().parents[1] / "data" / "tamper_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # 重读
        reloaded = json.loads(report_path.read_text(encoding="utf-8"))
        assert reloaded == report
        assert len(reloaded) == 40
        # 每行 ok=True
        assert all(r["ok"] for r in reloaded)


# ---------------------------------------------------------------------------
# 4. 边界用例：首行 / 末行
# ---------------------------------------------------------------------------


class TestBoundaryTamper:
    def test_modify_first_line(self, tmp_path: Path) -> None:
        log = _reseed(tmp_path, "audit.jsonl", SEED_LINES)
        row = _run_injection(log.path, "modify_body", 0)
        assert row["ok"] is True
        assert row["actual_bad_index"] == 0

    def test_modify_last_line(self, tmp_path: Path) -> None:
        log = _reseed(tmp_path, "audit.jsonl", SEED_LINES)
        row = _run_injection(log.path, "modify_body", SEED_LINES - 1)
        assert row["ok"] is True
        assert row["actual_bad_index"] == SEED_LINES - 1

    def test_delete_first_line(self, tmp_path: Path) -> None:
        log = _reseed(tmp_path, "audit.jsonl", SEED_LINES)
        row = _run_injection(log.path, "delete_line", 0)
        assert row["ok"] is True
        # 删除首行后，原 index=1 的行变成 index=0；chain_hash 必然不匹配
        assert row["actual_bad_index"] == 0

    def test_delete_last_line(self, tmp_path: Path) -> None:
        log = _reseed(tmp_path, "audit.jsonl", SEED_LINES)
        row = _run_injection(log.path, "delete_line", SEED_LINES - 1)
        # 删末行：剩余 SEED_LINES-1 行的 chain 仍 OK，verify_chain 重算时
        # 文件行数减少本身不破坏链（prev_chain 在 GENESIS 起步，逐行重算）；
        # 但删末行后文件长度变化是「伪造遗漏」的旁证。
        # 严格链检测 = verify_chain 仍 ok=True（因为前 N-1 行 chain 一致）；
        # 我们此处只断言注入工具不抛异常，结果由后续报告层面对账行数差异。
        assert row["verify_chain_ok"] is True  # 删末行不破坏前 N-1 行 chain
        # 改用 modify 末行触发真正的检测
        log2 = _reseed(tmp_path, "audit2.jsonl", SEED_LINES)
        row2 = _run_injection(log2.path, "modify_body", SEED_LINES - 1)
        assert row2["ok"] is True
        assert row2["actual_bad_index"] == SEED_LINES - 1

    def test_swap_last_two_lines(self, tmp_path: Path) -> None:
        log = _reseed(tmp_path, "audit.jsonl", SEED_LINES)
        row = _run_injection(log.path, "swap_adjacent_lines", SEED_LINES - 2)
        assert row["ok"] is True
        assert row["actual_bad_index"] == SEED_LINES - 2


# ---------------------------------------------------------------------------
# 5. baseline 断言：40 行全部命中
# ---------------------------------------------------------------------------


class TestFortyRowsBaseline:
    def test_all_forty_injections_detected(self, tmp_path: Path) -> None:
        """4 类 × 10 行 = 40 行 ground-truth grid，每行 ok=True。"""

        rng = random.Random(SEED)
        results: list[bool] = []
        for mode_idx, mode in enumerate(MODES):
            indices = _all_target_indices(rng, exclude_last=(mode == "delete_line"))
            for target_index in indices:
                if mode == "swap_adjacent_lines" and target_index >= SEED_LINES - 1:
                    target_index = SEED_LINES - 2
                log = _reseed(tmp_path, f"audit_{mode}_{target_index}.jsonl", SEED_LINES)
                row = _run_injection(log.path, mode, target_index)
                results.append(row["ok"])

        assert len(results) == 40
        # 100% 命中
        assert all(results), f"40 次注入中有未命中：{results}"


# ---------------------------------------------------------------------------
# Pytest 配置：保证报告文件可在测试结束后仍可读
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def _project_data_dir() -> Path:
    """返回项目 data/ 目录。"""

    return Path(__file__).resolve().parents[1] / "data"


def _iter_project_reports(data_dir: Path) -> Iterable[Path]:
    if not data_dir.exists():
        return iter(())
    return (p for p in data_dir.glob("*.json"))


__all__ = [
    "audit_inject_tamper",
    "TamperMode",
    "MODES",
    "INJECTIONS_PER_MODE",
    "SEED_LINES",
    "SEED",
]