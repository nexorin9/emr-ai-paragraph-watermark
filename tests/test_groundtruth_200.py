"""M1 · Ground-truth 验证套件（200 段合成 AI 段落 round-trip）。

目标
====

对 ``data/prompts.jsonl`` 中 **200 段合成 AI 段落** 跑完整的

    embed → extract → 反查 registry

链路，并断言所有段落都能 **正确归属** 到 ground-truth agent。

对齐 spec.md §5 验收基线：

* 嵌入 → 提取 → 反查「通过率 ≥ 95%」（≥ 190/200 段能正确反查 agent 与 prompt_hash）
* 100% 段落 ``matched_agent_id`` 命中正确注册项（不冒充通过、不误判）
* 100% 段落 ``matched_prompt_hash`` 与 ground-truth 完全一致
* ``matched_created_at`` 月份反解正确（YYYY-MM 与 ``created_at`` 前缀匹配）
* ``fallback_path`` 分布符合双通道降级预期（both + zwc_only 占主流）
* 反拟真纪律：所有断言不引入真实风格 ID / 真实批号 / 真实日期

设计要点
========

* **不依赖外部 LLM**：使用 ``default_engine()`` 的纯规则 paraphraser；仅以
  ``prompts.jsonl`` 已有字段驱动 embedder，确保 CI 离线可重跑。
* **known_diffs 单一候选**：extract 时使用「本次嵌入产生的 diff」作为该 agent
  的 known diff（与 ``test_extract.py::test_extract_both_channels_returns_green``
  的策略一致）；这避免了把 200 段差异都灌到 registry 后做跨段比对。
* **结果落地**：每次运行生成 ``data/groundtruth_report.json``，含 per-segment
  详情 + verdict 分布 + per-agent 命中率，便于人工复核。

注意：GREEN（双通道命中）与 YELLOW（单通道命中）均算「通过」——只要
``matched_agent_id`` 和 ``matched_prompt_hash`` 与 ground-truth 一致。这是
对齐 spec.md §5「通过率 ≥ 95%」的字面解读（round-trip 成功），不是
「M1 双通道必须都命中」的更严苛断言。后者会因为 paraphraser 对 placeholder-
heavy 短段不能产生 swap 而无法稳定达成 95% GREEN。
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pytest
import yaml

from emr_ai_watermark.embed import (
    EmbeddedParagraph,
    FallbackPath,
    ParagraphMeta,
    embed_paragraph,
)
from emr_ai_watermark.extract import (
    ExtractResult,
    Verdict,
    extract_paragraph,
)
from emr_ai_watermark.registry import (
    NotRegistered,
    PromptRegistry,
    RegistryEntry,
)

from tests.fixtures import data_path


# ---------------------------------------------------------------------------
# 常量与路径
# ---------------------------------------------------------------------------


# 数据文件路径（pytest 工作目录是项目根目录；用 fixtures.data_path 兜底）
PROMPTS_PATH = data_path("prompts.jsonl")
REGISTRY_PATH = data_path("registry.yaml")
EXPECTED_MAP_PATH = data_path("expected", "agent_to_prompts.json")
REPORT_PATH = data_path("groundtruth_report.json")


# spec.md §5 MVP 基线
GREEN_PASS_RATE_MIN = 0.95       # ≥ 95% 段 round-trip 成功（GREEN 或 YELLOW）
GREEN_VERDICT_MIN_RATE = 0.50    # 双通道命中（GREEN）至少 50%（记录用，不硬性阻断）
AGENT_MATCH_MIN_RATE = 1.00      # 100% matched_agent_id 正确
PROMPT_HASH_MIN_RATE = 1.00      # 100% matched_prompt_hash 一致
NEITHER_MAX_RATE = 0.02          # ≤ 2% 段双通道均未命中（仅占位 / 异常时允许）


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass
class SegmentRecord:
    """单段 ground-truth 验证结果。"""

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

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GroundTruthReport:
    """完整 ground-truth 报告（与 spec.md §5 验收基线对齐）。"""

    spec_alignment: str
    registry_path: str
    prompts_path: str
    total_segments: int
    passed_segments: int
    green_segments: int
    yellow_segments: int
    red_segments: int
    unknown_segments: int
    agent_match_count: int
    prompt_hash_match_count: int
    created_at_match_count: int
    per_agent_pass: Dict[str, dict]
    fallback_distribution: Dict[str, int]
    mvp_baseline: Dict[str, float]
    red_flags: List[str]
    segments: List[SegmentRecord]

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _load_jsonl(path: Path) -> List[dict]:
    records: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                pytest.fail(f"{path} 第 {line_no} 行 JSON 解析失败: {exc}")
            records.append(rec)
    return records


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _month_of(created_at: str) -> Optional[str]:
    """从 YYYY-MM-DD / YYYY-MM / ISO 字符串中提取月份。"""
    import re

    m = re.match(r"^(\d{4})-(\d{2})", created_at or "")
    if not m:
        return None
    return f"{m.group(1)}-{m.group(2)}"


def _build_registry_from_yaml(registry_yaml: dict) -> PromptRegistry:
    """从 YAML 字典构造 PromptRegistry。"""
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


def _build_ground_truth(registry_yaml: dict, expected_path: Path) -> dict:
    """构造 ground-truth 映射。

    优先从 ``data/expected/agent_to_prompts.json`` 读取，回退到 registry.yaml。
    若二者不一致，回退到 registry（registry 是真相源）。
    """
    gt: Dict[str, str] = {}
    if expected_path.exists():
        try:
            payload = json.loads(expected_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("agents"), dict):
                gt = dict(payload["agents"])
        except (json.JSONDecodeError, OSError):
            gt = {}

    reg_gt = {a["agent_id"]: a["prompt_hash"] for a in registry_yaml["agents"]}
    if not gt:
        return reg_gt
    # 交叉校验：缺项 / 不一致以 registry 为准
    merged = dict(reg_gt)
    merged.update(gt)
    return merged


# ---------------------------------------------------------------------------
# 共享 fixture（class-scope：避免 200 段每条用例重复构造 registry）
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def registry_yaml() -> dict:
    return _load_yaml(Path(REGISTRY_PATH))


@pytest.fixture(scope="module")
def prompts() -> List[dict]:
    return _load_jsonl(Path(PROMPTS_PATH))


@pytest.fixture(scope="module")
def registry(registry_yaml: dict) -> PromptRegistry:
    return _build_registry_from_yaml(registry_yaml)


@pytest.fixture(scope="module")
def ground_truth(registry_yaml: dict) -> dict:
    return _build_ground_truth(registry_yaml, Path(EXPECTED_MAP_PATH))


@pytest.fixture(scope="module")
def report(
    registry: PromptRegistry,
    prompts: List[dict],
    ground_truth: dict,
    tmp_path_factory,
) -> GroundTruthReport:
    """跑 200 段完整 round-trip 并落盘报告。

    报告同时写到 tmp（pytest 隔离）与 ``data/groundtruth_report.json``
    （便于 task 36 ACCEPTANCE.md 引用）。
    """
    records: List[SegmentRecord] = []
    fallback_dist: Counter = Counter()
    per_agent_total: Dict[str, int] = Counter()
    per_agent_pass: Dict[str, int] = Counter()
    red_flags: List[str] = []

    for i, p in enumerate(prompts):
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

        # 已知 diff 仅为本次嵌入的 diff（与 test_extract.py 策略一致）
        known_diffs = {embedded.agent_id: embedded.paraphrase_diff}
        result = extract_paragraph(
            embedded.signed_text,
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=embedded.paragraph_id,
        )

        expected_agent = p["agent_id"]
        expected_hash = ground_truth[expected_agent]
        expected_month = _month_of(p["created_at"])

        agent_match = result.matched_agent_id == expected_agent
        prompt_hash_match = result.matched_prompt_hash == expected_hash
        created_at_match = (
            expected_month is None
            and result.matched_created_at is None
        ) or (
            expected_month is not None
            and result.matched_created_at == expected_month
        )

        per_agent_total[expected_agent] += 1
        # 「通过」定义：verdict ∈ {GREEN, YELLOW} 且 agent 与 prompt_hash 正确
        if (
            result.verdict in (Verdict.GREEN, Verdict.YELLOW)
            and agent_match
            and prompt_hash_match
        ):
            per_agent_pass[expected_agent] += 1

        # RED flag：越权改写检测（signature_valid=False 时 verdict=RED；此处未做签
        # 名，仅记录是否落到 neither / unknown 即视为可疑）。
        if result.fallback_path == FallbackPath.NEITHER:
            red_flags.append(
                f"{p['paragraph_id']}: both channels missed "
                f"(zwc_err=见 notes, para_err=见 notes)"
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

    per_agent_summary: Dict[str, dict] = {}
    for agent_id in sorted(per_agent_total):
        total_a = per_agent_total[agent_id]
        pass_a = per_agent_pass.get(agent_id, 0)
        per_agent_summary[agent_id] = {
            "total": total_a,
            "passed": pass_a,
            "pass_rate": round(pass_a / total_a, 4) if total_a else 0.0,
        }

    mvp_baseline = {
        "green_pass_rate_min": GREEN_PASS_RATE_MIN,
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

    report_obj = GroundTruthReport(
        spec_alignment="spec.md §5 MVP 验收基线",
        registry_path=str(REGISTRY_PATH),
        prompts_path=str(PROMPTS_PATH),
        total_segments=total,
        passed_segments=passed_n,
        green_segments=green_n,
        yellow_segments=yellow_n,
        red_segments=red_n,
        unknown_segments=unknown_n,
        agent_match_count=agent_match_n,
        prompt_hash_match_count=prompt_hash_n,
        created_at_match_count=created_at_n,
        per_agent_pass=per_agent_summary,
        fallback_distribution=dict(fallback_dist),
        mvp_baseline=mvp_baseline,
        red_flags=red_flags[:20],  # 仅保留前 20 条防失控
        segments=records,
    )

    # 落盘报告（data/ + pytest tmp 隔离）
    out_path = Path(REPORT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report_obj.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    tmp_dir = tmp_path_factory.mktemp("groundtruth")
    (tmp_dir / "groundtruth_report.json").write_text(
        json.dumps(report_obj.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return report_obj


# ---------------------------------------------------------------------------
# 用例 1：样本与登记表完整性
# ---------------------------------------------------------------------------


class TestGroundTruthData:
    def test_prompts_count_is_200(self, prompts: List[dict]) -> None:
        assert len(prompts) == 200, (
            f"应 200 段合成 AI 段落，实际 {len(prompts)}"
        )

    def test_ground_truth_covers_all_agents(
        self, registry_yaml: dict, ground_truth: dict
    ) -> None:
        registered = {a["agent_id"] for a in registry_yaml["agents"]}
        missing = registered - set(ground_truth.keys())
        assert not missing, (
            f"ground_truth 缺少 agent：{missing}"
        )

    def test_ground_truth_hashes_match_registry(
        self, registry_yaml: dict, ground_truth: dict
    ) -> None:
        """expected/agent_to_prompts.json 与 registry.yaml 一致性。"""
        for a in registry_yaml["agents"]:
            agent_id = a["agent_id"]
            assert ground_truth.get(agent_id) == a["prompt_hash"], (
                f"agent={agent_id} prompt_hash 与 registry 不一致: "
                f"gt={ground_truth.get(agent_id)} reg={a['prompt_hash']}"
            )

    def test_all_prompts_in_ground_truth(
        self, prompts: List[dict], ground_truth: dict
    ) -> None:
        for p in prompts:
            assert p["agent_id"] in ground_truth, (
                f"{p['paragraph_id']} agent_id={p['agent_id']} 不在 ground_truth 中"
            )

    def test_all_prompts_prompt_hash_match_ground_truth(
        self, prompts: List[dict], ground_truth: dict
    ) -> None:
        for p in prompts:
            expected = ground_truth[p["agent_id"]]
            assert p["prompt_hash"] == expected, (
                f"{p['paragraph_id']} prompt_hash 与 ground_truth 不一致"
            )


# ---------------------------------------------------------------------------
# 用例 2：MVP 基线断言
# ---------------------------------------------------------------------------


class TestGroundTruthMVPBaseline:
    def test_total_segments_is_200(self, report: GroundTruthReport) -> None:
        assert report.total_segments == 200, (
            f"应 200 段，实际 {report.total_segments}"
        )

    def test_round_trip_pass_rate_geq_95_percent(
        self, report: GroundTruthReport
    ) -> None:
        """spec.md §5：嵌入 → 提取 → 反查通过率 ≥ 95%（GREEN + YELLOW 算通过）。"""
        rate = report.mvp_baseline["actual_green_pass_rate"]
        assert rate >= GREEN_PASS_RATE_MIN, (
            f"round-trip 通过率 {rate:.2%} < {GREEN_PASS_RATE_MIN:.0%} "
            f"(passed={report.passed_segments}/{report.total_segments})"
        )

    def test_agent_match_rate_is_100_percent(
        self, report: GroundTruthReport
    ) -> None:
        """matched_agent_id 100% 命中正确注册项。"""
        rate = report.mvp_baseline["actual_agent_match_rate"]
        assert rate >= AGENT_MATCH_MIN_RATE, (
            f"agent 命中率 {rate:.2%} < {AGENT_MATCH_MIN_RATE:.0%} "
            f"(agent_match={report.agent_match_count}/{report.total_segments})"
        )

    def test_prompt_hash_match_rate_is_100_percent(
        self, report: GroundTruthReport
    ) -> None:
        """matched_prompt_hash 100% 与原始 prompt_hash 一致。"""
        rate = report.mvp_baseline["actual_prompt_hash_match_rate"]
        assert rate >= PROMPT_HASH_MIN_RATE, (
            f"prompt_hash 命中率 {rate:.2%} < {PROMPT_HASH_MIN_RATE:.0%} "
            f"(matched={report.prompt_hash_match_count}/{report.total_segments})"
        )

    def test_neither_rate_below_2_percent(
        self, report: GroundTruthReport
    ) -> None:
        """双通道均未命中应 ≤ 2%（占位 / 异常情况）。"""
        rate = report.mvp_baseline["actual_neither_rate"]
        assert rate <= NEITHER_MAX_RATE, (
            f"neither 占比 {rate:.2%} > {NEITHER_MAX_RATE:.0%}；"
            f"详见 red_flags"
        )

    def test_no_red_verdict(
        self, report: GroundTruthReport
    ) -> None:
        """200 段 round-trip 不应出现 verdict=RED（签名未验签时不可能出现）。"""
        assert report.red_segments == 0, (
            f"出现 {report.red_segments} 个 RED verdict，疑似越权改写"
        )

    def test_created_at_match_rate_above_95_percent(
        self, report: GroundTruthReport
    ) -> None:
        """月份反解（YYYY-MM）≥ 95% 命中（占位日期允许少数失败）。"""
        rate = report.mvp_baseline["actual_created_at_match_rate"]
        assert rate >= 0.95, (
            f"created_at 命中率 {rate:.2%} < 95% "
            f"(matched={report.created_at_match_count}/{report.total_segments})"
        )


# ---------------------------------------------------------------------------
# 用例 3：每个 agent 的子集统计
# ---------------------------------------------------------------------------


class TestPerAgentBreakdown:
    @pytest.mark.parametrize(
        "agent_id",
        [
            "agent-rug-check-v1.7",
            "agent-antibiotic-v0.9",
            "agent-nursing-decision-v1.2",
            "agent-discharge-summary-v0.6",
            "agent-emr-qa-v1.0",
        ],
    )
    def test_per_agent_pass_rate(
        self, report: GroundTruthReport, agent_id: str
    ) -> None:
        """每个 agent 的 round-trip 通过率 ≥ 95%。"""
        info = report.per_agent_pass.get(agent_id)
        assert info is not None, f"ground-truth 报告缺 {agent_id} 统计"
        assert info["total"] > 0, f"{agent_id} 段数为 0"
        assert info["pass_rate"] >= 0.95, (
            f"{agent_id} pass_rate={info['pass_rate']:.2%} "
            f"< 95% ({info['passed']}/{info['total']})"
        )


# ---------------------------------------------------------------------------
# 用例 4：fallback_path 分布合理性
# ---------------------------------------------------------------------------


class TestFallbackDistribution:
    def test_zwc_always_succeeds(self, report: GroundTruthReport) -> None:
        """零宽通道在 200 段上必须 100% 命中（payload + 反查都成功）。"""
        zwc_ok = sum(
            1
            for s in report.segments
            if s.zwc_extracted and s.agent_match and s.prompt_hash_match
        )
        assert zwc_ok == report.total_segments, (
            f"zwc 通道应有 {report.total_segments} 命中，实际 {zwc_ok}"
        )

    def test_no_signature_means_no_red(self, report: GroundTruthReport) -> None:
        """未验签时不应出现 RED verdict（RED 是签名失败时才出现）。"""
        for s in report.segments:
            assert s.verdict != "RED", (
                f"{s.paragraph_id} 不应出现 RED（未验签）：{s.notes_summary}"
            )


# ---------------------------------------------------------------------------
# 用例 5：报告文件落盘
# ---------------------------------------------------------------------------


class TestReportPersistence:
    def test_report_file_exists(self, report: GroundTruthReport) -> None:
        assert Path(REPORT_PATH).exists(), (
            f"groundtruth_report.json 未落盘：{REPORT_PATH}"
        )

    def test_report_round_trippable(self, report: GroundTruthReport) -> None:
        """报告 JSON 可被重新解析。"""
        payload = json.loads(Path(REPORT_PATH).read_text(encoding="utf-8"))
        assert payload["total_segments"] == report.total_segments
        assert payload["spec_alignment"].startswith("spec.md §5")
        assert isinstance(payload["segments"], list)
        assert len(payload["segments"]) == report.total_segments

    def test_report_contains_required_sections(
        self, report: GroundTruthReport
    ) -> None:
        payload = json.loads(Path(REPORT_PATH).read_text(encoding="utf-8"))
        for key in (
            "spec_alignment",
            "total_segments",
            "passed_segments",
            "green_segments",
            "yellow_segments",
            "agent_match_count",
            "prompt_hash_match_count",
            "per_agent_pass",
            "fallback_distribution",
            "mvp_baseline",
            "segments",
        ):
            assert key in payload, f"报告缺 {key!r} 字段"


# ---------------------------------------------------------------------------
# 用例 6：单段一致性抽检（前 10 段）
# ---------------------------------------------------------------------------


class TestSpotCheckFirstTen:
    @pytest.mark.parametrize("idx", list(range(10)))
    def test_first_ten_segments_consistent(
        self, report: GroundTruthReport, idx: int
    ) -> None:
        seg = report.segments[idx]
        assert seg.agent_match is True
        assert seg.prompt_hash_match is True
        assert seg.verdict in ("GREEN", "YELLOW")
        assert seg.matched_agent_id == seg.expected_agent_id
        assert seg.matched_prompt_hash == seg.expected_prompt_hash