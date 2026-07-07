#!/usr/bin/env python3
"""tools/run_groundtruth.py — Ground-truth 验证 CLI 入口。

功能
====

跑 ``data/prompts.jsonl`` 中 200 段合成 AI 段落的 **完整 round-trip**：

    embed → extract → 反查 PromptRegistry → 落盘 groundtruth_report.json

并把指标摘要打到 stdout，便于 CI grep / 月报导出。

与 pytest 的关系
================

* 本 CLI 复用 ``tests/test_groundtruth_200.py::report`` fixture 的实现逻辑
  （同样调用 ``embed_paragraph`` + ``extract_paragraph`` + ``PromptRegistry``），
  但**不依赖 pytest**——便于在 CI 流水线、生产环境、无 pytest 环境的最小镜像
  中独立运行。
* 输出报告路径可通过 ``--out`` 自定义；默认落 ``data/groundtruth_report.json``。
* ``--strict-green`` 开关：把 spec.md §5 MVP 基线收紧到「≥ 95% 必须 verdict=GREEN」
  （默认关闭，因为 placeholder-heavy 短段的 paraphraser 通常无 swap）。

退出码
======

* ``0`` — round-trip 通过率 ≥ ``--min-pass-rate``（默认 95%）
* ``1`` — 通过率不达标 / 文件解析失败 / 其它异常

反拟真纪律
==========

* 本工具只读 ``data/prompts.jsonl`` + ``data/registry.yaml``；
* 输出报告 ``groundtruth_report.json`` 仅含 ``<EXAMPLE_*>`` 占位符与 SM3 hex，
  不会引入真实风格 ID / 真实日期 / 真实批号。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml

# 允许 ``python tools/run_groundtruth.py`` 直接运行（无包环境）
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from emr_ai_watermark.embed import (  # noqa: E402
    FallbackPath,
    ParagraphMeta,
    embed_paragraph,
)
from emr_ai_watermark.extract import (  # noqa: E402
    Verdict,
    extract_paragraph,
)
from emr_ai_watermark.registry import PromptRegistry, RegistryEntry  # noqa: E402


DEFAULT_PROMPTS = _ROOT / "data" / "prompts.jsonl"
DEFAULT_REGISTRY = _ROOT / "data" / "registry.yaml"
DEFAULT_OUT = _ROOT / "data" / "groundtruth_report.json"
DEFAULT_EXPECTED = _ROOT / "data" / "expected" / "agent_to_prompts.json"


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass
class SegmentRecord:
    paragraph_id: str
    expected_agent_id: str
    expected_prompt_hash: str
    expected_created_at_month: str
    embed_fallback_path: str
    matched_agent_id: Optional[str]
    matched_prompt_hash: Optional[str]
    matched_created_at: Optional[str]
    verdict: str
    zwc_extracted: bool
    paraphrase_extracted: bool
    fallback_path: str
    notes_summary: str
    agent_match: bool
    prompt_hash_match: bool
    created_at_match: bool


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _load_jsonl(path: Path) -> List[dict]:
    out: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path} 第 {line_no} 行 JSON 解析失败: {exc}")
    return out


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _month_of(created_at: str) -> Optional[str]:
    m = re.match(r"^(\d{4})-(\d{2})", created_at or "")
    if not m:
        return None
    return f"{m.group(1)}-{m.group(2)}"


def _build_registry(registry_yaml: dict) -> PromptRegistry:
    entries = {
        a["agent_id"]: RegistryEntry(
            agent_id=a["agent_id"],
            role=a.get("role", ""),
            department=a.get("department", ""),
            prompt_version=a.get("prompt_version", "1.0.0"),
            prompt_hash=a["prompt_hash"],
            training_cutoff_month=a["training_cutoff_month"],
            model_family=a.get("model_family", ""),
            notes=a.get("notes", ""),
        )
        for a in registry_yaml["agents"]
    }
    return PromptRegistry(_entries=entries)


def _ground_truth(registry_yaml: dict, expected_path: Path) -> Dict[str, str]:
    reg_gt = {a["agent_id"]: a["prompt_hash"] for a in registry_yaml["agents"]}
    if not expected_path.exists():
        return reg_gt
    try:
        payload = json.loads(expected_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return reg_gt
    agents = payload.get("agents") if isinstance(payload, dict) else None
    if not isinstance(agents, dict):
        return reg_gt
    merged = dict(reg_gt)
    merged.update(agents)
    return merged


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def run_groundtruth(
    prompts_path: Path,
    registry_path: Path,
    expected_path: Path,
    out_path: Path,
) -> dict:
    registry_yaml = _load_yaml(registry_path)
    registry = _build_registry(registry_yaml)
    gt = _ground_truth(registry_yaml, expected_path)
    prompts = _load_jsonl(prompts_path)

    if not prompts:
        raise SystemExit(f"prompts 文件为空：{prompts_path}")

    records: List[SegmentRecord] = []
    fallback_dist: Counter = Counter()
    red_flags: List[str] = []

    for p in prompts:
        meta = ParagraphMeta(
            paragraph_id=p["paragraph_id"],
            text=p["text"],
            agent_id=p["agent_id"],
            prompt_hash=p["prompt_hash"],
            hospital_id=p["hospital_id"],
            created_at=p["created_at"],
        )
        embedded = embed_paragraph(meta)
        fallback_dist[embedded.fallback_path.value] += 1

        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}
        result = extract_paragraph(
            embedded.signed_text,
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
        )

        expected_agent = p["agent_id"]
        expected_hash = gt[expected_agent]
        expected_month = _month_of(p["created_at"])

        agent_match = result.matched_agent_id == expected_agent
        prompt_hash_match = result.matched_prompt_hash == expected_hash
        created_at_match = (expected_month is None and result.matched_created_at is None) or (
            expected_month is not None and result.matched_created_at == expected_month
        )

        if result.fallback_path == FallbackPath.NEITHER:
            red_flags.append(
                f"{p['paragraph_id']}: both channels missed"
            )

        records.append(
            SegmentRecord(
                paragraph_id=p["paragraph_id"],
                expected_agent_id=expected_agent,
                expected_prompt_hash=expected_hash,
                expected_created_at_month=expected_month or "",
                embed_fallback_path=embedded.fallback_path.value,
                matched_agent_id=result.matched_agent_id,
                matched_prompt_hash=result.matched_prompt_hash,
                matched_created_at=result.matched_created_at,
                verdict=result.verdict.value,
                zwc_extracted=result.zwc_extracted,
                paraphrase_extracted=result.paraphrase_extracted,
                fallback_path=result.fallback_path.value,
                notes_summary="; ".join(result.notes),
                agent_match=agent_match,
                prompt_hash_match=prompt_hash_match,
                created_at_match=created_at_match,
            )
        )

    total = len(records)
    green_n = sum(1 for r in records if r.verdict == "GREEN")
    yellow_n = sum(1 for r in records if r.verdict == "YELLOW")
    red_n = sum(1 for r in records if r.verdict == "RED")
    unknown_n = sum(1 for r in records if r.verdict == "UNKNOWN")
    passed_n = sum(
        1
        for r in records
        if r.verdict in ("GREEN", "YELLOW")
        and r.agent_match
        and r.prompt_hash_match
    )
    agent_match_n = sum(1 for r in records if r.agent_match)
    prompt_hash_n = sum(1 for r in records if r.prompt_hash_match)
    created_at_n = sum(1 for r in records if r.created_at_match)

    # per-agent
    per_agent_total: Counter = Counter()
    per_agent_pass: Counter = Counter()
    for r in records:
        per_agent_total[r.expected_agent_id] += 1
        if r.verdict in ("GREEN", "YELLOW") and r.agent_match and r.prompt_hash_match:
            per_agent_pass[r.expected_agent_id] += 1
    per_agent_summary = {
        a: {
            "total": per_agent_total[a],
            "passed": per_agent_pass[a],
            "pass_rate": round(per_agent_pass[a] / per_agent_total[a], 4) if per_agent_total[a] else 0.0,
        }
        for a in sorted(per_agent_total)
    }

    mvp = {
        "green_pass_rate_min": 0.95,
        "actual_green_pass_rate": round(passed_n / total, 4) if total else 0.0,
        "actual_green_verdict_rate": round(green_n / total, 4) if total else 0.0,
        "actual_yellow_verdict_rate": round(yellow_n / total, 4) if total else 0.0,
        "actual_red_verdict_rate": round(red_n / total, 4) if total else 0.0,
        "actual_unknown_verdict_rate": round(unknown_n / total, 4) if total else 0.0,
        "actual_neither_rate": round(
            sum(1 for r in records if r.fallback_path == "neither") / total, 4
        ) if total else 0.0,
        "actual_agent_match_rate": round(agent_match_n / total, 4) if total else 0.0,
        "actual_prompt_hash_match_rate": round(prompt_hash_n / total, 4) if total else 0.0,
        "actual_created_at_match_rate": round(created_at_n / total, 4) if total else 0.0,
    }

    payload = {
        "spec_alignment": "spec.md §5 MVP 验收基线",
        "registry_path": str(registry_path),
        "prompts_path": str(prompts_path),
        "total_segments": total,
        "passed_segments": passed_n,
        "green_segments": green_n,
        "yellow_segments": yellow_n,
        "red_segments": red_n,
        "unknown_segments": unknown_n,
        "agent_match_count": agent_match_n,
        "prompt_hash_match_count": prompt_hash_n,
        "created_at_match_count": created_at_n,
        "per_agent_pass": per_agent_summary,
        "fallback_distribution": dict(fallback_dist),
        "mvp_baseline": mvp,
        "red_flags": red_flags[:20],
        "segments": [asdict(r) for r in records],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_groundtruth",
        description=(
            "跑 200 段合成 AI 段落 round-trip（embed → extract → "
            "反查 PromptRegistry）并落盘 groundtruth_report.json"
        ),
    )
    p.add_argument(
        "--prompts", type=Path, default=DEFAULT_PROMPTS,
        help="合成 AI 段落 JSONL 路径",
    )
    p.add_argument(
        "--registry", type=Path, default=DEFAULT_REGISTRY,
        help="Prompt/Agent 注册表 YAML 路径",
    )
    p.add_argument(
        "--expected", type=Path, default=DEFAULT_EXPECTED,
        help="ground-truth 期望映射 JSON 路径",
    )
    p.add_argument(
        "--out", type=Path, default=DEFAULT_OUT,
        help="输出报告 JSON 路径",
    )
    p.add_argument(
        "--min-pass-rate", type=float, default=0.95,
        help="最小 round-trip 通过率（默认 0.95）",
    )
    p.add_argument(
        "--strict-green", action="store_true",
        help="把基线收紧到「verdict=GREEN ≥ min-pass-rate」",
    )
    p.add_argument(
        "--quiet", action="store_true",
        help="仅打印 FAIL 信息；通过时静默退出",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        payload = run_groundtruth(
            prompts_path=args.prompts,
            registry_path=args.registry,
            expected_path=args.expected,
            out_path=args.out,
        )
    except (FileNotFoundError, IsADirectoryError, OSError) as exc:
        print(f"[run_groundtruth] 文件错误：{exc}", file=sys.stderr)
        return 1

    mvp = payload["mvp_baseline"]
    total = payload["total_segments"]
    if args.strict_green:
        pass_rate = mvp["actual_green_verdict_rate"]
        label = "GREEN"
    else:
        pass_rate = mvp["actual_green_pass_rate"]
        label = "round-trip"

    failed = pass_rate < args.min_pass_rate

    if not args.quiet or failed:
        print(f"[run_groundtruth] total={total}  passed={payload['passed_segments']}  "
              f"green={payload['green_segments']}  yellow={payload['yellow_segments']}  "
              f"red={payload['red_segments']}  unknown={payload['unknown_segments']}")
        print(f"[run_groundtruth] {label} pass rate = {pass_rate:.2%} "
              f"(min {args.min_pass_rate:.0%})")
        print(f"[run_groundtruth] agent_match_rate = {mvp['actual_agent_match_rate']:.2%}")
        print(f"[run_groundtruth] prompt_hash_match_rate = "
              f"{mvp['actual_prompt_hash_match_rate']:.2%}")
        print(f"[run_groundtruth] fallback = {payload['fallback_distribution']}")
        print(f"[run_groundtruth] report = {args.out}")

    if failed:
        print(f"[run_groundtruth] FAIL: {label} pass rate {pass_rate:.2%} "
              f"< {args.min_pass_rate:.0%}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())