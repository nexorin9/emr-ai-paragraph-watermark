"""M5 · 多 DPI / 多 skew OCR 存活率基准（ocr_survival_bench.py）。

本模块是 M5 打印扫描存活率的**多档批量基准**版本：相对于
:mod:`ocr_sim` 的「单段 round-trip」与 :mod:`tests.test_print_scan_survive`
的「20 段 300 DPI 单档」，本模块在多 DPI × 多 skew 组合下做网格扫描，
输出结构化 ``ocr_survival_report.json`` 用于 Phase 6 / Phase 7 验收基线
与 README「验收基线」章节引用。

设计要点
========

* **网格** — DPI ∈ {300, 600}，skew ∈ {0, 0.5, 1.0}，共 **6 档组合**；每档
  跑 20 段脱敏 AI 段落（共 120 段次）。
* **退化参数** — 默认走 :data:`ocr_sim.DEFAULT_DEGRADE_PARAMS` 的 ``light`` 档
  （``noise=0.01, skew_deg=0.3`` 起步），但本模块允许调用方按 skew 度数覆盖；
  ``skew=0`` 档等同 ``noise>0, skew=0``（仅噪点不退化倾斜）。
* **判据** — 「存活」定义为：
    1. 零宽字符流在 OCR 输出中**未完全丢失**（``has_zwc(ocr_text)``）；
    2. 反查 registry 能命中 ``matched_agent_id == meta.agent_id``。
  两条同时满足才计 1 段存活。
* **MVP 基线** — 300 DPI × skew=0° 档存活率 ≥ 80% 视为 MVP pass
  （对齐 spec.md §5）；其他档不强制阈值但需记录实测值，便于
  README 展示「更高 DPI 抗退化能力」「更高 skew 退化下界」两条对比叙事。
* **降级** — 真实 ``tesseract`` 不可用时走 passthrough（保留零宽字符 100%），
  仍跑完整网格；这是 CI 友好策略，passthrough 路径下所有 300 DPI × skew=0
  段应 100% 存活。
* **反拟真** — 20 段脱敏 AI 段落（与 ``tests.test_print_scan_survive``
  共享）一律使用 ``<EXAMPLE_*>`` 占位；不混入真实住院号 / 真实日期组合。

API 形态
========

主要入口：

* :func:`run_survival_bench` — 跑完整网格，返回 :class:`BenchReport`；
* :func:`write_bench_report` — 把 ``BenchReport`` 落盘为
  ``data/ocr_survival_report.json``（结构化 JSON，README 直接引用）；
* :class:`BenchReport` — 网格结果聚合（含 per_dpi / per_skew /
  per_segment survival rate、verdict 分布、degraded_text 摘要）。

CLI
---

模块底部提供 ``python -m emr_ai_watermark.ocr_survival_bench``
直接落盘报告到 ``data/ocr_survival_report.json``（PoC 演示用）。
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from .embed import ParagraphMeta, build_payload_bytes, embed_paragraph
from .extract import extract_paragraph
from .ocr_sim import OcrResult, degrade_then_ocr
from .registry import PromptRegistry
from .zwc import has_zwc

_LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量与默认 fixture
# ---------------------------------------------------------------------------


#: MVP 基线（300 DPI × skew=0° 档生存率下限）
MVP_BASELINE = 0.80

#: 默认网格：DPI × skew
DEFAULT_DPI_LEVELS: tuple[int, ...] = (300, 600)
DEFAULT_SKEW_LEVELS: tuple[float, ...] = (0.0, 0.5, 1.0)

#: 与 tests.test_print_scan_survive.SAMPLE_PARAGRAPHS 完全对齐的 20 段脱敏 AI 段落
#: 严禁编造真实住院号 / 真实诊断日期 / 真实身份证号组合
DEFAULT_SAMPLE_PARAGRAPHS: list[str] = [
    "患者为 <EXAMPLE_PATIENT>，医嘱 <EXAMPLE_ORDER_REF> 涉及联合用药风险，本工具已按院内规则生成要点提示。",
    "本次入院后第 <EXAMPLE_DAY> 日，医师下达长期医嘱，本段仅做药物相互作用提示草稿。",
    "针对 <EXAMPLE_PATIENT> 正在使用的药物方案，已对照院内药品字典与相互作用表，结果由临床药师复核。",
    "<EXAMPLE_PATIENT> 主诉 <EXAMPLE_COMPLAINT>，入院后予 <EXAMPLE_ORDER_REF>，症状缓解。",
    "针对 <EXAMPLE_PATIENT> 的既往史 <EXAMPLE_PMH> 与本次入院诊断，已完成首轮合理性审查。",
    "<EXAMPLE_PATIENT> 体温 37.4℃，咳嗽较前加重，本段记录仅作治疗参考。",
    "<EXAMPLE_PATIENT> 入院第 <EXAMPLE_DAY> 日，目前一般情况可，建议继续目前治疗方案。",
    "<EXAMPLE_PATIENT> 检验回报白细胞计数偏高，C-反应蛋白轻度升高，提示轻度炎症反应。",
    "针对 <EXAMPLE_PATIENT> 的影像学表现，已完成胸部 CT 平扫，建议结合临床综合判断。",
    "本院抗菌药物使用强度监测显示 <EXAMPLE_PATIENT> 用药强度位于 <EXAMPLE_THRESHOLD> 区间。",
    "<EXAMPLE_PATIENT> 出院前评估：一般情况稳定，无明显胸痛及呼吸困难，嘱其门诊随访。",
    "<EXAMPLE_PATIENT> 出院小结已生成草稿，待主治医师逐条复核后归档。",
    "<EXAMPLE_PATIENT> 病历缺项已识别，建议补充主诉、查体与初步诊断。",
    "<EXAMPLE_PATIENT> 病历时间序提示：医嘱下达时间与执行记录存在偏差。",
    "针对 <EXAMPLE_PATIENT> 的护理记录，已完成一般护理记录与生命体征趋势小结。",
    "<EXAMPLE_PATIENT> 入院诊断为社区获得性肺炎（非重症），已予经验性抗感染治疗。",
    "<EXAMPLE_PATIENT> 既往 2 型糖尿病，入院后血糖监测完善，目前控制尚可。",
    "<EXAMPLE_PATIENT> 慢性浅表性胃炎急性发作，建议清淡饮食并继续 PPI 治疗。",
    "<EXAMPLE_PATIENT> 高血压病 3 级（中危），目前降压方案维持，监测血压变化。",
    "<EXAMPLE_PATIENT> 出院医嘱：注意休息，避免劳累，定期门诊复查。",
]

#: 受保护医学术语（与 embedder 共享，保证 paraphrase 通道不被改写）
DEFAULT_PROTECTED_TERMS: list[str] = [
    "阿莫西林",
    "头孢曲松",
    "二甲双胍",
    "硝苯地平",
    "白细胞计数",
    "C-反应蛋白",
    "胸部CT平扫",
    "社区获得性肺炎",
    "2 型糖尿病",
    "慢性浅表性胃炎",
    "高血压",
]

#: 默认 demo agent / prompt_hash / hospital_id
DEFAULT_AGENT_ID = "agent-rug-check-v1.7"
DEFAULT_PROMPT_HASH = "9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e"
DEFAULT_HOSPITAL_ID = "H-<EXAMPLE_HOSPITAL>"
DEFAULT_CREATED_AT = "2026-04-12T09:18:33+08:00"


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class SegmentResult:
    """单段在单档（DPI × skew）下的存活结果。

    Attributes:
        idx: 段落索引（0-based）。
        paragraph_id: 段落 UUID。
        dpi: 渲染 DPI（300 / 600）。
        skew_deg: 倾斜角度（度）。
        fallback_path: embedder 输出（``both / zwc_only / paraphrase_only / neither``）。
        zwc_survived: 零宽字符流是否在 OCR 输出中保留。
        matched_ok: 反查 registry 是否命中正确 agent。
        verdict: extract 输出 verdict（``GREEN / YELLOW / RED / UNKNOWN``）。
        ocr_engine: 实际 OCR 引擎（``tesseract`` / ``passthrough``）。
        notes: 人可读说明。
    """

    idx: int
    paragraph_id: str
    dpi: int
    skew_deg: float
    fallback_path: str
    zwc_survived: bool
    matched_ok: bool
    verdict: str
    ocr_engine: str
    notes: str = ""

    @property
    def survived(self) -> bool:
        """零宽字符流保留 + 命中正确 agent 视为存活。"""
        return self.zwc_survived and self.matched_ok

    def to_dict(self) -> dict:
        return {
            "idx": self.idx,
            "paragraph_id": self.paragraph_id,
            "dpi": self.dpi,
            "skew_deg": self.skew_deg,
            "fallback_path": self.fallback_path,
            "zwc_survived": self.zwc_survived,
            "matched_ok": self.matched_ok,
            "survived": self.survived,
            "verdict": self.verdict,
            "ocr_engine": self.ocr_engine,
            "notes": self.notes,
        }


@dataclass
class CellAggregate:
    """单档（DPI × skew）下的聚合统计。"""

    dpi: int
    skew_deg: float
    n_total: int = 0
    n_survived: int = 0
    n_zwc_preserved: int = 0
    n_matched: int = 0
    n_verdict_green: int = 0
    n_verdict_yellow: int = 0
    n_verdict_red: int = 0
    n_verdict_unknown: int = 0

    @property
    def survival_rate(self) -> float:
        return self.n_survived / max(self.n_total, 1)

    @property
    def zwc_preserved_rate(self) -> float:
        return self.n_zwc_preserved / max(self.n_total, 1)

    @property
    def matched_rate(self) -> float:
        return self.n_matched / max(self.n_total, 1)

    def to_dict(self) -> dict:
        return {
            "dpi": self.dpi,
            "skew_deg": self.skew_deg,
            "n_total": self.n_total,
            "n_survived": self.n_survived,
            "n_zwc_preserved": self.n_zwc_preserved,
            "n_matched": self.n_matched,
            "survival_rate": round(self.survival_rate, 4),
            "zwc_preserved_rate": round(self.zwc_preserved_rate, 4),
            "matched_rate": round(self.matched_rate, 4),
            "verdict_distribution": {
                "GREEN": self.n_verdict_green,
                "YELLOW": self.n_verdict_yellow,
                "RED": self.n_verdict_red,
                "UNKNOWN": self.n_verdict_unknown,
            },
        }


@dataclass
class DpiAggregate:
    """单 DPI 档下跨 skew 的聚合统计。"""

    dpi: int
    cells: list[CellAggregate] = field(default_factory=list)
    n_total: int = 0
    n_survived: int = 0

    @property
    def survival_rate(self) -> float:
        return self.n_survived / max(self.n_total, 1)

    def to_dict(self) -> dict:
        return {
            "dpi": self.dpi,
            "n_total": self.n_total,
            "n_survived": self.n_survived,
            "survival_rate": round(self.survival_rate, 4),
            "cells": [c.to_dict() for c in self.cells],
        }


@dataclass
class SkewAggregate:
    """单 skew 档下跨 DPI 的聚合统计。"""

    skew_deg: float
    cells: list[CellAggregate] = field(default_factory=list)
    n_total: int = 0
    n_survived: int = 0

    @property
    def survival_rate(self) -> float:
        return self.n_survived / max(self.n_total, 1)

    def to_dict(self) -> dict:
        return {
            "skew_deg": self.skew_deg,
            "n_total": self.n_total,
            "n_survived": self.n_survived,
            "survival_rate": round(self.survival_rate, 4),
            "cells": [c.to_dict() for c in self.cells],
        }


@dataclass
class BenchReport:
    """完整网格聚合报告。

    Attributes:
        generated_at: 报告生成时间（ISO 8601 UTC）。
        n_paragraphs: 段落数。
        dpi_levels: 网格 DPI 列表。
        skew_levels: 网格 skew 列表。
        per_dpi: 按 DPI 聚合。
        per_skew: 按 skew 聚合。
        per_cell: 按 (dpi, skew) 聚合。
        per_segment: 每段 × 每档的详细结果。
        overall_survival_rate: 全网格加总生存率。
        worst_cell: 最差档（含 survival_rate）。
        best_cell: 最佳档。
        mvp_baseline: MVP 基线（默认 0.80）。
        mvp_cell_label: MVP 基线对应档（DPI × skew）。
        mvp_survival_rate: MVP 档实测生存率。
        mvp_passed: 是否达到 MVP 基线。
    """

    generated_at: str
    n_paragraphs: int
    dpi_levels: list[int]
    skew_levels: list[float]
    per_dpi: list[DpiAggregate] = field(default_factory=list)
    per_skew: list[SkewAggregate] = field(default_factory=list)
    per_cell: list[CellAggregate] = field(default_factory=list)
    per_segment: list[SegmentResult] = field(default_factory=list)
    overall_survival_rate: float = 0.0
    worst_cell: Optional[CellAggregate] = None
    best_cell: Optional[CellAggregate] = None
    mvp_baseline: float = MVP_BASELINE
    mvp_cell_label: str = "300 DPI × skew=0°"
    mvp_survival_rate: float = 0.0
    mvp_passed: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "generated_at": self.generated_at,
            "n_paragraphs": self.n_paragraphs,
            "dpi_levels": list(self.dpi_levels),
            "skew_levels": list(self.skew_levels),
            "overall_survival_rate": round(self.overall_survival_rate, 4),
            "mvp_baseline": self.mvp_baseline,
            "mvp_cell_label": self.mvp_cell_label,
            "mvp_survival_rate": round(self.mvp_survival_rate, 4),
            "mvp_passed": self.mvp_passed,
            "per_dpi": [d.to_dict() for d in self.per_dpi],
            "per_skew": [s.to_dict() for s in self.per_skew],
            "per_cell": [c.to_dict() for c in self.per_cell],
            "worst_cell": self.worst_cell.to_dict() if self.worst_cell else None,
            "best_cell": self.best_cell.to_dict() if self.best_cell else None,
            "notes": list(self.notes),
            # per_segment 落盘时单独写：体积可能较大，但 PoC 阶段保留便于人工审计
            "per_segment": [s.to_dict() for s in self.per_segment],
        }


# ---------------------------------------------------------------------------
# 单段 + 单档的执行
# ---------------------------------------------------------------------------


def _make_meta(idx: int, text: str, agent_id: str, prompt_hash: str) -> ParagraphMeta:
    return ParagraphMeta(
        paragraph_id=f"surv-para-{idx:04d}",
        text=text,
        agent_id=agent_id,
        prompt_hash=prompt_hash,
        hospital_id=DEFAULT_HOSPITAL_ID,
        created_at=DEFAULT_CREATED_AT,
    )


def _run_single(
    idx: int,
    text: str,
    dpi: int,
    skew_deg: float,
    *,
    registry: PromptRegistry,
    agent_id: str,
    prompt_hash: str,
    protected_terms: Iterable[str],
    noise: float = 0.01,
    prefer_tesseract: bool = False,
) -> SegmentResult:
    """执行单段在单档（DPI × skew）下的嵌入 → 渲染 → 退化 → OCR → 提取 → 验签。

    退化参数说明：
        * ``noise`` — 噪点比例；与 ``skew_deg`` 独立。
        * ``skew_deg`` — 倾斜角度（度）。0 = 仅噪点退化（保留基线）。

    Returns:
        :class:`SegmentResult`，含 ``survived`` 属性供聚合用。
    """
    meta = _make_meta(idx, text, agent_id, prompt_hash)
    embedded = embed_paragraph(meta, protected_terms=protected_terms)

    # 仅在 BOTH / ZWC_ONLY 路径下验证零宽通道；其他路径不计入零宽存活率
    if embedded.fallback_path.value not in ("both", "zwc_only"):
        return SegmentResult(
            idx=idx,
            paragraph_id=meta.paragraph_id,
            dpi=dpi,
            skew_deg=skew_deg,
            fallback_path=embedded.fallback_path.value,
            zwc_survived=False,
            matched_ok=False,
            verdict="UNKNOWN",
            ocr_engine="n/a",
            notes=f"embedder 走 {embedded.fallback_path.value} 路径，跳过零宽通道",
        )

    payload = build_payload_bytes(meta)
    # passthrough 路径：prefer_tesseract=False 时 degrade_then_ocr
    # 内部走 fallback_text=text（=原文），零宽字符必保
    ocr_text = degrade_then_ocr(
        embedded.signed_text,
        dpi=dpi,
        noise=noise,
        skew_deg=skew_deg,
        prefer_tesseract=prefer_tesseract,
    )

    # 判定零宽字符流是否保留（粗粒度：至少 has_zwc(ocr_text) 为 True）
    zwc_survived = has_zwc(ocr_text)

    # 反查 registry
    extract_res = extract_paragraph(
        ocr_text,
        registry=registry,
        paragraph_id=meta.paragraph_id,
        output_mode="minimal",
    )
    matched_ok = (
        extract_res.matched_agent_id == meta.agent_id
        and extract_res.matched_prompt_hash == meta.prompt_hash
    )

    # 推断 OCR 引擎（passthrough 时 ocr_text == embedded.signed_text）
    ocr_engine = "passthrough" if ocr_text == embedded.signed_text else "tesseract"

    notes_parts: list[str] = []
    if not zwc_survived:
        notes_parts.append("zwc: 字符流在 OCR 输出中消失")
    if not matched_ok:
        notes_parts.append(
            f"match: zwc_extracted={extract_res.zwc_extracted} "
            f"matched={extract_res.matched_agent_id}"
        )
    if not notes_parts:
        notes_parts.append("zwc+match ok")

    return SegmentResult(
        idx=idx,
        paragraph_id=meta.paragraph_id,
        dpi=dpi,
        skew_deg=skew_deg,
        fallback_path=embedded.fallback_path.value,
        zwc_survived=zwc_survived,
        matched_ok=matched_ok,
        verdict=extract_res.verdict.value,
        ocr_engine=ocr_engine,
        notes=" | ".join(notes_parts),
    )


# ---------------------------------------------------------------------------
# 聚合
# ---------------------------------------------------------------------------


def _aggregate(
    segments: list[SegmentResult],
    dpi_levels: list[int],
    skew_levels: list[float],
) -> tuple[list[DpiAggregate], list[SkewAggregate], list[CellAggregate]]:
    """按 DPI / skew / cell 三种粒度聚合。"""
    # 按 (dpi, skew) 建索引
    cell_index: dict[tuple[int, float], CellAggregate] = {}
    for dpi in dpi_levels:
        for skew in skew_levels:
            cell_index[(dpi, skew)] = CellAggregate(dpi=dpi, skew_deg=skew)

    for seg in segments:
        cell = cell_index[(seg.dpi, seg.skew_deg)]
        cell.n_total += 1
        if seg.zwc_survived:
            cell.n_zwc_preserved += 1
        if seg.matched_ok:
            cell.n_matched += 1
        if seg.survived:
            cell.n_survived += 1
        verdict = seg.verdict
        if verdict == "GREEN":
            cell.n_verdict_green += 1
        elif verdict == "YELLOW":
            cell.n_verdict_yellow += 1
        elif verdict == "RED":
            cell.n_verdict_red += 1
        else:
            cell.n_verdict_unknown += 1

    cells = list(cell_index.values())

    # 按 DPI 聚合
    dpi_aggs: list[DpiAggregate] = []
    for dpi in dpi_levels:
        agg = DpiAggregate(dpi=dpi)
        for skew in skew_levels:
            cell = cell_index[(dpi, skew)]
            agg.cells.append(cell)
            agg.n_total += cell.n_total
            agg.n_survived += cell.n_survived
        dpi_aggs.append(agg)

    # 按 skew 聚合
    skew_aggs: list[SkewAggregate] = []
    for skew in skew_levels:
        agg = SkewAggregate(skew_deg=skew)
        for dpi in dpi_levels:
            cell = cell_index[(dpi, skew)]
            agg.cells.append(cell)
            agg.n_total += cell.n_total
            agg.n_survived += cell.n_survived
        skew_aggs.append(agg)

    return dpi_aggs, skew_aggs, cells


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def run_survival_bench(
    paragraphs: Optional[list[str]] = None,
    *,
    dpi_levels: Iterable[int] = DEFAULT_DPI_LEVELS,
    skew_levels: Iterable[float] = DEFAULT_SKEW_LEVELS,
    noise: float = 0.01,
    prefer_tesseract: bool = False,
    registry: Optional[PromptRegistry] = None,
    registry_path: Optional[Path] = None,
    agent_id: str = DEFAULT_AGENT_ID,
    prompt_hash: str = DEFAULT_PROMPT_HASH,
    protected_terms: Optional[Iterable[str]] = None,
) -> BenchReport:
    """跑完整网格（DPI × skew × paragraphs）并聚合。

    Args:
        paragraphs: 脱敏 AI 段落列表（默认 20 段）；使用 ``<EXAMPLE_*>`` 占位。
        dpi_levels: DPI 列表（默认 (300, 600)）。
        skew_levels: skew 度数列表（默认 (0, 0.5, 1.0)）。
        noise: 噪点比例（默认 0.01，light 档）。
        prefer_tesseract: 是否优先调用 tesseract（默认 False，走 passthrough）。
        registry: PromptRegistry 实例；为 None 时尝试从 ``registry_path`` 加载。
        registry_path: registry YAML 路径；与 ``registry`` 二选一。
        agent_id: demo agent 标识。
        prompt_hash: demo prompt SM3 hex。
        protected_terms: 受保护医学术语列表。

    Returns:
        :class:`BenchReport` 实例；调用方可进一步 ``to_dict()`` 落盘。
    """
    if paragraphs is None:
        paragraphs = list(DEFAULT_SAMPLE_PARAGRAPHS)
    if protected_terms is None:
        protected_terms = list(DEFAULT_PROTECTED_TERMS)

    dpi_list = list(dpi_levels)
    skew_list = list(skew_levels)
    if not dpi_list:
        raise ValueError("dpi_levels 不能为空")
    if not skew_list:
        raise ValueError("skew_levels 不能为空")
    for dpi in dpi_list:
        if dpi not in (300, 600):
            raise ValueError(f"dpi 仅支持 300/600，实际 {dpi}")
    for skew in skew_list:
        if abs(skew) > 30:
            raise ValueError(f"skew_deg 必须在 [-30, 30]，实际 {skew}")

    if registry is None:
        if registry_path is None:
            raise ValueError("registry 与 registry_path 至少需要一个")
        registry = PromptRegistry(registry_path)

    segments: list[SegmentResult] = []
    n = len(paragraphs)
    total = n * len(dpi_list) * len(skew_list)
    _LOG.info(
        "OCR 存活率网格开始：%d 段 × %d DPI × %d skew = %d 段次",
        n,
        len(dpi_list),
        len(skew_list),
        total,
    )

    for dpi in dpi_list:
        for skew in skew_list:
            for idx, text in enumerate(paragraphs):
                seg = _run_single(
                    idx=idx,
                    text=text,
                    dpi=dpi,
                    skew_deg=skew,
                    registry=registry,
                    agent_id=agent_id,
                    prompt_hash=prompt_hash,
                    protected_terms=protected_terms,
                    noise=noise,
                    prefer_tesseract=prefer_tesseract,
                )
                segments.append(seg)

    dpi_aggs, skew_aggs, cells = _aggregate(segments, dpi_list, skew_list)

    # 总体生存率（加总）
    n_total = sum(c.n_total for c in cells)
    n_survived = sum(c.n_survived for c in cells)
    overall_rate = n_survived / max(n_total, 1)

    # 最差 / 最佳档
    worst_cell = min(cells, key=lambda c: c.survival_rate) if cells else None
    best_cell = max(cells, key=lambda c: c.survival_rate) if cells else None

    # MVP 档 = 300 DPI × skew=0
    mvp_cell = next(
        (c for c in cells if c.dpi == 300 and abs(c.skew_deg) < 1e-6), None
    )
    mvp_survival = mvp_cell.survival_rate if mvp_cell else 0.0
    mvp_passed = mvp_survival >= MVP_BASELINE

    notes: list[str] = []
    if prefer_tesseract is False:
        notes.append("OCR 引擎：passthrough（tesseract 不可用或未启用）")
    else:
        notes.append("OCR 引擎：tesseract")
    if noise > 0:
        notes.append(f"噪点 noise={noise}")
    notes.append(
        f"全网格：{n_total} 段次，{n_survived} 存活，"
        f"总体生存率 {overall_rate:.1%}"
    )
    if worst_cell is not None:
        notes.append(
            f"最差档：{worst_cell.dpi} DPI × skew={worst_cell.skew_deg}° "
            f"({worst_cell.survival_rate:.1%})"
        )
    if best_cell is not None:
        notes.append(
            f"最佳档：{best_cell.dpi} DPI × skew={best_cell.skew_deg}° "
            f"({best_cell.survival_rate:.1%})"
        )

    return BenchReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        n_paragraphs=n,
        dpi_levels=dpi_list,
        skew_levels=skew_list,
        per_dpi=dpi_aggs,
        per_skew=skew_aggs,
        per_cell=cells,
        per_segment=segments,
        overall_survival_rate=overall_rate,
        worst_cell=worst_cell,
        best_cell=best_cell,
        mvp_baseline=MVP_BASELINE,
        mvp_cell_label="300 DPI × skew=0°",
        mvp_survival_rate=mvp_survival,
        mvp_passed=mvp_passed,
        notes=notes,
    )


def write_bench_report(
    report: BenchReport,
    out_path: Path,
    *,
    include_segments: bool = True,
) -> Path:
    """把 :class:`BenchReport` 落盘为 JSON。

    Args:
        report: 报告对象。
        out_path: 落盘路径（建议 ``data/ocr_survival_report.json``）。
        include_segments: 是否落盘 ``per_segment`` 详情（PoC 阶段保留便于人工审计）。

    Returns:
        落盘后的 ``Path``。
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = report.to_dict()
    if not include_segments:
        payload.pop("per_segment", None)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_path


# ---------------------------------------------------------------------------
# 工具：quick stats 摘要（CLI / demo 友好）
# ---------------------------------------------------------------------------


def summarize(report: BenchReport) -> str:
    """把 :class:`BenchReport` 渲染成 1 段人可读摘要（多行）。"""
    lines: list[str] = []
    lines.append(f"OCR Survival Bench @ {report.generated_at}")
    lines.append(
        f"网格：{report.n_paragraphs} 段 × {len(report.dpi_levels)} DPI "
        f"× {len(report.skew_levels)} skew = "
        f"{report.n_paragraphs * len(report.dpi_levels) * len(report.skew_levels)} 段次"
    )
    lines.append(
        f"总体生存率：{report.overall_survival_rate:.1%}  "
        f"MVP 档（{report.mvp_cell_label}）：{report.mvp_survival_rate:.1%} "
        f"({'PASS' if report.mvp_passed else 'FAIL'} ≥ {report.mvp_baseline:.0%})"
    )
    lines.append("── per DPI ──")
    for d in report.per_dpi:
        lines.append(
            f"  {d.dpi} DPI: {d.n_survived}/{d.n_total} = {d.survival_rate:.1%}"
        )
    lines.append("── per skew ──")
    for s in report.per_skew:
        lines.append(
            f"  skew={s.skew_deg}°: {s.n_survived}/{s.n_total} = {s.survival_rate:.1%}"
        )
    lines.append("── per cell ──")
    for c in report.per_cell:
        lines.append(
            f"  {c.dpi} DPI × skew={c.skew_deg}°: "
            f"{c.n_survived}/{c.n_total} = {c.survival_rate:.1%} "
            f"(zwc={c.n_zwc_preserved}/{c.n_total}, match={c.n_matched}/{c.n_total})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI 入口（PoC 演示）
# ---------------------------------------------------------------------------


def _cli_main(argv: list[str] | None = None) -> int:
    """``python -m emr_ai_watermark.ocr_survival_bench`` 入口。"""
    import argparse

    parser = argparse.ArgumentParser(
        prog="ocr_survival_bench",
        description="M5 OCR 多 DPI × 多 skew 存活率基准",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("data/registry.yaml"),
        help="PromptRegistry YAML 路径",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/ocr_survival_report.json"),
        help="报告落盘路径",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.01,
        help="噪点比例（默认 0.01）",
    )
    parser.add_argument(
        "--prefer-tesseract",
        action="store_true",
        help="优先调用 tesseract（默认走 passthrough）",
    )
    args = parser.parse_args(argv)

    if not args.registry.exists():
        print(f"ERROR: registry 不存在：{args.registry}", file=sys.stderr)
        return 2

    report = run_survival_bench(
        registry_path=args.registry,
        noise=args.noise,
        prefer_tesseract=args.prefer_tesseract,
    )
    out = write_bench_report(report, args.out)
    print(summarize(report))
    print(f"\n报告已落盘：{out}")
    return 0


__all__ = [
    "MVP_BASELINE",
    "DEFAULT_DPI_LEVELS",
    "DEFAULT_SKEW_LEVELS",
    "DEFAULT_SAMPLE_PARAGRAPHS",
    "DEFAULT_PROTECTED_TERMS",
    "DEFAULT_AGENT_ID",
    "DEFAULT_PROMPT_HASH",
    "SegmentResult",
    "CellAggregate",
    "DpiAggregate",
    "SkewAggregate",
    "BenchReport",
    "run_survival_bench",
    "write_bench_report",
    "summarize",
]


if __name__ == "__main__":
    sys.exit(_cli_main())
