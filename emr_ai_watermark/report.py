"""M8 · 批量审计报告生成器（report.py）。

设计要点
========

* **月度报告** — 扫审计 JSONL，按 ``period``（YYYY-MM）筛出当月行；
  统计动作（embed / extract / verify）、verdict（green / yellow / red /
  unknown）、agent_id Top-5、prompt_hash 变更次数，并附**申诉材料草稿**
  （RED 行 + 上下文）便于质控员一键导出。
* **三件套导出** — :class:`ReportBundle` 同时产出 HTML / JSON / Markdown
  三种格式；HTML 用于院领导/医保办阅读，JSON 用于归档与回查，Markdown
  用于 PR / 工单附件。
* **CLI 友好** — :func:`generate_monthly_report` 返回 :class:`ReportBundle`，
  调用方按需取 ``bundle.html_path`` / ``bundle.json_path`` / ``bundle.markdown_path``；
  缺省 period = 当月（UTC today）。**不**写任何待审计文件到 ``out_dir`` 之外。
* **异常隔离** — 报告生成失败时显式抛 :class:`ReportError`，CLI 端捕获后
  提示「审计日志读取失败」等可读信息；不静默吞下任何错误。

反拟真纪律
==========

* 报告**仅**基于审计 JSONL 业务字段（actor_id / action / verdict /
  paragraph_id / agent_id / signature_valid），**绝不**编造任何真实
  病程段、患者标识、住院号。
* Top-5 agent 列表仅含审计行中出现过的 ``agent_id``；空时输出 ``[]``，
  绝不伪造。
* 申诉材料草稿仅含「行号 + paragraph_id + verdict + notes」等人可读
  摘要，**不**粘贴原始病程正文。

异常层级::

    ReportError
    ├── ReportConfigError       (period 非法 / 参数类型错)
    ├── ReportInputError        (JSONL 缺失 / 解析失败)
    └── ReportBundleError       (写盘失败)
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Union

from .audit import AuditLog, AuditError

_LOG = logging.getLogger("emr_ai_watermark.report")

# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class ReportError(Exception):
    """report 模块通用异常基类。"""


class ReportConfigError(ReportError):
    """参数非法（period 格式错 / 类型错）。"""


class ReportInputError(ReportError):
    """输入审计 JSONL 缺失 / 解析失败。"""


class ReportBundleError(ReportError):
    """输出目录不可写 / 写盘失败。"""


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# period 格式 YYYY-MM
_PERIOD_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")

# 合法 action / verdict 枚举（与 audit.py 对齐）
_VALID_ACTIONS: frozenset[str] = frozenset({"embed", "extract", "verify"})
_VALID_VERDICTS: frozenset[str] = frozenset({"green", "yellow", "red", "unknown"})

# 默认输出文件名
_DEFAULT_HTML_FILENAME = "monthly_report.html"
_DEFAULT_JSON_FILENAME = "monthly_report.json"
_DEFAULT_MARKDOWN_FILENAME = "monthly_report.md"

# Top-N agent 默认 5
DEFAULT_TOP_N_AGENTS: int = 5

# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReportStats:
    """月度报告统计摘要（人可读 + JSON-safe）。

    字段：
        period              YYYY-MM（字符串）
        total_records       本期审计行总数
        action_distribution {action: count}
        verdict_distribution {verdict: count}
        verdict_percent      {verdict: percent ∈ [0, 100]}（保留 2 位小数）
        signature_valid_dist {True: n_valid, False: n_invalid, None: n_unsigned}
        top_agents          Top-N agents（按出现次数倒序；元组列表稳定）
        unique_agents       全部 agent_id 集合数
        prompt_hash_changes prompt_hash 切换次数（相邻行不同 prompt_hash 计数）
        unique_prompt_hashes 本期出现过的 prompt_hash 集合数
        first_timestamp     最早 ISO 8601
        last_timestamp      最晚 ISO 8601
    """

    period: str
    total_records: int
    action_distribution: dict[str, int] = field(default_factory=dict)
    verdict_distribution: dict[str, int] = field(default_factory=dict)
    verdict_percent: dict[str, float] = field(default_factory=dict)
    signature_valid_dist: dict[str, int] = field(default_factory=dict)
    top_agents: list[tuple[str, int]] = field(default_factory=list)
    unique_agents: int = 0
    prompt_hash_changes: int = 0
    unique_prompt_hashes: int = 0
    first_timestamp: str = ""
    last_timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "period": self.period,
            "total_records": self.total_records,
            "action_distribution": dict(self.action_distribution),
            "verdict_distribution": dict(self.verdict_distribution),
            "verdict_percent": dict(self.verdict_percent),
            "signature_valid_dist": dict(self.signature_valid_dist),
            "top_agents": [list(item) for item in self.top_agents],
            "unique_agents": self.unique_agents,
            "prompt_hash_changes": self.prompt_hash_changes,
            "unique_prompt_hashes": self.unique_prompt_hashes,
            "first_timestamp": self.first_timestamp,
            "last_timestamp": self.last_timestamp,
        }


@dataclass(frozen=True)
class AppealDraftItem:
    """申诉材料草稿一行（RED verdict）。"""

    line_index: int
    paragraph_id: str
    agent_id: str
    verdict: str
    timestamp: str
    actor_id: str
    signature_valid: Optional[bool]
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_index": self.line_index,
            "paragraph_id": self.paragraph_id,
            "agent_id": self.agent_id,
            "verdict": self.verdict,
            "timestamp": self.timestamp,
            "actor_id": self.actor_id,
            "signature_valid": self.signature_valid,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ReportBundle:
    """月度报告三件套（HTML / JSON / Markdown）的落盘结果。

    调用方读取 ``*_path`` 即可获知输出文件位置；正文已落盘，**不**在
    内存中再保留一份（避免大报告占内存）。
    """

    html_path: Path
    json_path: Path
    markdown_path: Path
    stats: ReportStats
    appeal_drafts: list[AppealDraftItem]

    def to_dict(self) -> dict[str, Any]:
        return {
            "html_path": str(self.html_path),
            "json_path": str(self.json_path),
            "markdown_path": str(self.markdown_path),
            "stats": self.stats.to_dict(),
            "appeal_drafts": [item.to_dict() for item in self.appeal_drafts],
        }


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _validate_period(period: str) -> str:
    """校验 period 格式（YYYY-MM）；非法抛 :class:`ReportConfigError`。"""

    if not isinstance(period, str):
        raise ReportConfigError(f"period 必须为 str，实际 {type(period).__name__}")
    if not _PERIOD_RE.match(period):
        raise ReportConfigError(
            f"period 格式非法 {period!r}，期望 YYYY-MM（如 2026-07）"
        )
    return period


def _default_period() -> str:
    """默认 period = 当月 UTC。"""

    return datetime.now(tz=timezone.utc).strftime("%Y-%m")


def _matches_period(timestamp: str, period: str) -> bool:
    """审计行 ``timestamp``（ISO 8601）是否落在 ``period`` 月份内。

    实现：解析 ``timestamp`` 头 7 字符（YYYY-MM）直接比对；
    无法解析时按 None 处理并 WARN。
    """

    if not timestamp:
        return False
    if len(timestamp) < 7:
        return False
    return timestamp[:7] == period


def _compute_verdict_percent(
    verdict_dist: dict[str, int], total: int
) -> dict[str, float]:
    """verdict → 百分比（保留 2 位小数；total=0 时全 0.0）。"""

    if total <= 0:
        return {v: 0.0 for v in _VALID_VERDICTS}
    out: dict[str, float] = {}
    for v in _VALID_VERDICTS:
        n = verdict_dist.get(v, 0)
        out[v] = round(n * 100.0 / total, 2)
    return out


def _compute_signature_valid_dist(
    records: list[dict[str, Any]],
) -> dict[str, int]:
    """signature_valid 分布；key ∈ {"valid", "invalid", "unsigned"}。"""

    out = {"valid": 0, "invalid": 0, "unsigned": 0}
    for rec in records:
        sv = rec.get("signature_valid")
        if sv is True:
            out["valid"] += 1
        elif sv is False:
            out["invalid"] += 1
        else:
            out["unsigned"] += 1
    return out


def _compute_top_agents(
    records: list[dict[str, Any]], top_n: int = DEFAULT_TOP_N_AGENTS
) -> tuple[list[tuple[str, int]], int]:
    """统计 agent_id 出现次数（按倒序）；返回 (top_n, unique_count)。"""

    counter: dict[str, int] = {}
    for rec in records:
        agent = rec.get("agent_id")
        if not agent or not isinstance(agent, str):
            continue
        counter[agent] = counter.get(agent, 0) + 1
    sorted_agents = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    return sorted_agents[:top_n], len(counter)


def _compute_prompt_hash_changes(records: list[dict[str, Any]]) -> tuple[int, int]:
    """统计 prompt_hash 切换次数 + 唯一数。"""

    hashes: list[str] = []
    for rec in records:
        ph = rec.get("prompt_hash")
        if isinstance(ph, str) and ph:
            hashes.append(ph)
    unique = len(set(hashes))
    changes = 0
    for prev, cur in zip(hashes, hashes[1:]):
        if prev != cur:
            changes += 1
    return changes, unique


def _first_last_timestamp(
    records: list[dict[str, Any]],
) -> tuple[str, str]:
    """最早 / 最晚 timestamp（按字符串字典序）。"""

    timestamps = [
        r.get("timestamp", "") for r in records if isinstance(r.get("timestamp"), str)
    ]
    timestamps = [t for t in timestamps if t]
    if not timestamps:
        return ("", "")
    return (min(timestamps), max(timestamps))


def _build_stats(records: list[dict[str, Any]], period: str) -> ReportStats:
    """聚合 ``records`` → :class:`ReportStats`。"""

    total = len(records)
    action_dist: dict[str, int] = {a: 0 for a in _VALID_ACTIONS}
    verdict_dist: dict[str, int] = {v: 0 for v in _VALID_VERDICTS}
    for rec in records:
        action = rec.get("action", "")
        if action in action_dist:
            action_dist[action] += 1
        verdict = rec.get("verdict", "")
        if verdict in verdict_dist:
            verdict_dist[verdict] += 1

    top_agents, unique_agents = _compute_top_agents(records)
    prompt_hash_changes, unique_prompt_hashes = _compute_prompt_hash_changes(records)
    first_ts, last_ts = _first_last_timestamp(records)
    sig_dist = _compute_signature_valid_dist(records)
    verdict_pct = _compute_verdict_percent(verdict_dist, total)

    return ReportStats(
        period=period,
        total_records=total,
        action_distribution=action_dist,
        verdict_distribution=verdict_dist,
        verdict_percent=verdict_pct,
        signature_valid_dist=sig_dist,
        top_agents=top_agents,
        unique_agents=unique_agents,
        prompt_hash_changes=prompt_hash_changes,
        unique_prompt_hashes=unique_prompt_hashes,
        first_timestamp=first_ts,
        last_timestamp=last_ts,
    )


def _build_appeal_drafts(records: list[dict[str, Any]]) -> list[AppealDraftItem]:
    """RED verdict 行 → 申诉材料草稿。"""

    drafts: list[AppealDraftItem] = []
    for idx, rec in enumerate(records):
        if rec.get("verdict") != "red":
            continue
        drafts.append(
            AppealDraftItem(
                line_index=idx,
                paragraph_id=str(rec.get("paragraph_id") or ""),
                agent_id=str(rec.get("agent_id") or ""),
                verdict="red",
                timestamp=str(rec.get("timestamp") or ""),
                actor_id=str(rec.get("actor_id") or ""),
                signature_valid=rec.get("signature_valid"),
                notes=str(rec.get("notes") or ""),
            )
        )
    return drafts


def _filter_records_by_period(
    records: list[dict[str, Any]], period: str
) -> list[dict[str, Any]]:
    """按 period 过滤审计行。"""

    return [r for r in records if _matches_period(r.get("timestamp", ""), period)]


# ---------------------------------------------------------------------------
# HTML / Markdown 渲染器
# ---------------------------------------------------------------------------


def _html_escape(text: str) -> str:
    """HTML 实体转义（仅 5 个基本字符；不依赖 html.escape 保持最小依赖）。"""

    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def _render_html(stats: ReportStats, drafts: list[AppealDraftItem]) -> str:
    """生成可打印的 HTML 月报（单文件，无外部 CSS 依赖）。"""

    rows_actions = "\n".join(
        f"        <tr><td>{a}</td><td>{stats.action_distribution.get(a, 0)}</td></tr>"
        for a in sorted(stats.action_distribution)
    )
    rows_verdicts = "\n".join(
        f"        <tr><td>{v}</td><td>{stats.verdict_distribution.get(v, 0)}</td>"
        f"<td>{stats.verdict_percent.get(v, 0.0):.2f}%</td></tr>"
        for v in sorted(stats.verdict_distribution)
    )
    rows_agents = "\n".join(
        f"        <tr><td>{_html_escape(a)}</td><td>{c}</td></tr>"
        for a, c in stats.top_agents
    )
    if not stats.top_agents:
        rows_agents = "        <tr><td colspan='2'><em>无数据</em></td></tr>"

    sig_dist = stats.signature_valid_dist
    draft_rows = "\n".join(
        f"        <tr><td>{d.line_index}</td><td>{_html_escape(d.paragraph_id)}</td>"
        f"<td>{_html_escape(d.agent_id)}</td><td>{_html_escape(d.timestamp)}</td>"
        f"<td>{_html_escape(d.actor_id)}</td>"
        f"<td>{'Y' if d.signature_valid else ('N' if d.signature_valid is False else '-')}</td>"
        f"<td>{_html_escape(d.notes)}</td></tr>"
        for d in drafts
    )
    if not drafts:
        draft_rows = "        <tr><td colspan='7'><em>无 RED 行；本期未触发申诉材料</em></td></tr>"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>病程 AI 水印月度报告 {stats.period}</title>
<style>
  body {{ font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif;
         max-width: 960px; margin: 24px auto; padding: 0 16px; color: #222; }}
  h1 {{ border-bottom: 2px solid #1f6feb; padding-bottom: 8px; }}
  h2 {{ margin-top: 32px; color: #1f6feb; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 8px; }}
  th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: left; }}
  th {{ background: #f4f6fa; }}
  tr:nth-child(even) td {{ background: #fafbfd; }}
  .meta {{ color: #555; font-size: 14px; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 10px;
           background: #eef3ff; color: #1f6feb; font-size: 12px; }}
  .red {{ color: #d1242f; font-weight: 600; }}
</style>
</head>
<body>
<h1>病程 AI 段落水印 · 月度报告</h1>
<p class="meta">报告期：<span class="pill">{stats.period}</span>　·
   生成时间：<span class="pill">{datetime.now(tz=timezone.utc).isoformat()}</span>　·
   审计行数：<span class="pill">{stats.total_records}</span></p>

<h2>1. 摘要</h2>
<ul>
  <li>审计行总数：<b>{stats.total_records}</b></li>
  <li>独立 agent 数：<b>{stats.unique_agents}</b>　·
      独立 prompt_hash 数：<b>{stats.unique_prompt_hashes}</b>　·
      prompt_hash 变更次数：<b>{stats.prompt_hash_changes}</b></li>
  <li>签名分布：valid={sig_dist.get('valid', 0)}　·
      invalid={sig_dist.get('invalid', 0)}　·
      unsigned={sig_dist.get('unsigned', 0)}</li>
  <li>时间跨度：<b>{stats.first_timestamp or '-'}</b>　至　<b>{stats.last_timestamp or '-'}</b></li>
</ul>

<h2>2. 动作（action）分布</h2>
<table>
  <tr><th>action</th><th>次数</th></tr>
{rows_actions}
</table>

<h2>3. Verdict 分布</h2>
<table>
  <tr><th>verdict</th><th>次数</th><th>占比</th></tr>
{rows_verdicts}
</table>

<h2>4. Top-{DEFAULT_TOP_N_AGENTS} agent</h2>
<table>
  <tr><th>agent_id</th><th>次数</th></tr>
{rows_agents}
</table>

<h2>5. 申诉材料草稿（仅 RED 行）</h2>
<p class="meta">质控员可将本节导出给医保办 / 信息科做申诉依据；仅含人可读摘要，<b>不含</b>原始病程正文。</p>
<table>
  <tr><th>行号</th><th>paragraph_id</th><th>agent_id</th><th>timestamp</th>
      <th>actor_id</th><th>sig</th><th>notes</th></tr>
{draft_rows}
</table>

<p class="meta">— 报告由 <code>emr_ai_watermark.report</code> 生成 · 不含任何疑似真实患者标识</p>
</body>
</html>
"""


def _render_markdown(stats: ReportStats, drafts: list[AppealDraftItem]) -> str:
    """生成 Markdown 月报。"""

    lines: list[str] = []
    lines.append(f"# 病程 AI 段落水印 · 月度报告 · {stats.period}\n")
    lines.append(
        f"_生成时间：{datetime.now(tz=timezone.utc).isoformat()}（UTC） · "
        f"审计行数：{stats.total_records}_\n"
    )

    # 1. 摘要
    lines.append("## 1. 摘要\n")
    lines.append(f"- 审计行总数：**{stats.total_records}**")
    lines.append(
        f"- 独立 agent 数：**{stats.unique_agents}** · "
        f"独立 prompt_hash 数：**{stats.unique_prompt_hashes}** · "
        f"prompt_hash 变更次数：**{stats.prompt_hash_changes}**"
    )
    sig_dist = stats.signature_valid_dist
    lines.append(
        f"- 签名分布：valid={sig_dist.get('valid', 0)} · "
        f"invalid={sig_dist.get('invalid', 0)} · "
        f"unsigned={sig_dist.get('unsigned', 0)}"
    )
    lines.append(
        f"- 时间跨度：**{stats.first_timestamp or '-'}** 至 **{stats.last_timestamp or '-'}**\n"
    )

    # 2. action
    lines.append("## 2. 动作（action）分布\n")
    lines.append("| action | 次数 |")
    lines.append("|---|---:|")
    for a in sorted(stats.action_distribution):
        lines.append(f"| {a} | {stats.action_distribution.get(a, 0)} |")
    lines.append("")

    # 3. verdict
    lines.append("## 3. Verdict 分布\n")
    lines.append("| verdict | 次数 | 占比 |")
    lines.append("|---|---:|---:|")
    for v in sorted(stats.verdict_distribution):
        lines.append(
            f"| {v} | {stats.verdict_distribution.get(v, 0)} | "
            f"{stats.verdict_percent.get(v, 0.0):.2f}% |"
        )
    lines.append("")

    # 4. top agents
    lines.append(f"## 4. Top-{DEFAULT_TOP_N_AGENTS} agent\n")
    if not stats.top_agents:
        lines.append("_无数据_\n")
    else:
        lines.append("| agent_id | 次数 |")
        lines.append("|---|---:|")
        for a, c in stats.top_agents:
            lines.append(f"| `{a}` | {c} |")
        lines.append("")

    # 5. 申诉材料草稿
    lines.append("## 5. 申诉材料草稿（仅 RED 行）\n")
    if not drafts:
        lines.append("_无 RED 行；本期未触发申诉材料。_\n")
    else:
        lines.append(
            "> 质控员可将本节导出给医保办 / 信息科做申诉依据；仅含人可读摘要，"
            "**不含**原始病程正文。\n"
        )
        lines.append("| 行号 | paragraph_id | agent_id | timestamp | actor_id | sig | notes |")
        lines.append("|---:|---|---|---|---|---|---|")
        for d in drafts:
            sig = (
                "Y"
                if d.signature_valid
                else ("N" if d.signature_valid is False else "-")
            )
            lines.append(
                f"| {d.line_index} | `{d.paragraph_id}` | `{d.agent_id}` | "
                f"{d.timestamp} | `{d.actor_id}` | {sig} | {d.notes} |"
            )
        lines.append("")

    lines.append(
        f"\n---\n_报告由 `emr_ai_watermark.report` 生成 · "
        f"不含任何疑似真实患者标识_\n"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def generate_monthly_report(
    jsonl_path: Union[str, Path],
    period: Optional[str] = None,
    out_dir: Union[str, Path] = Path("reports"),
    *,
    top_n_agents: int = DEFAULT_TOP_N_AGENTS,
) -> ReportBundle:
    """生成月度审计报告（HTML / JSON / Markdown 三件套）。

    Args:
        jsonl_path: 审计 JSONL 路径。
        period: YYYY-MM；默认当月（UTC）。
        out_dir: 输出目录（自动创建）。
        top_n_agents: Top-N agent 数（默认 5）。

    Returns:
        :class:`ReportBundle`：三件套路径 + 统计摘要 + 申诉材料草稿。

    Raises:
        ReportConfigError: period 非法 / 参数类型错。
        ReportInputError: JSONL 缺失 / 解析失败。
        ReportBundleError: 写盘失败。
    """

    # 1. 参数校验
    jsonl_path = Path(jsonl_path)
    if not jsonl_path.exists():
        raise ReportInputError(f"审计 JSONL 不存在：{jsonl_path}")
    out_dir = Path(out_dir)
    if top_n_agents < 1:
        raise ReportConfigError(f"top_n_agents 必须 ≥ 1，实际 {top_n_agents}")

    if period is None:
        period = _default_period()
    period = _validate_period(period)

    # 2. 读取审计行
    try:
        log = AuditLog(path=jsonl_path)
        all_records = log.read_records()
    except AuditError as exc:
        raise ReportInputError(f"读取审计 JSONL 失败：{exc}") from exc

    # 3. 按 period 过滤 + 聚合
    records = _filter_records_by_period(all_records, period)
    if top_n_agents != DEFAULT_TOP_N_AGENTS:
        # 用户显式指定 → 重新聚合
        stats = _build_stats_with_top_n(records, period, top_n_agents)
    else:
        stats = _build_stats(records, period)
    drafts = _build_appeal_drafts(records)

    # 4. 落盘
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        html_path = out_dir / _DEFAULT_HTML_FILENAME
        json_path = out_dir / _DEFAULT_JSON_FILENAME
        md_path = out_dir / _DEFAULT_MARKDOWN_FILENAME
        html_path.write_text(
            _render_html(stats, drafts), encoding="utf-8"
        )
        json_path.write_text(
            json.dumps(
                {
                    "stats": stats.to_dict(),
                    "appeal_drafts": [d.to_dict() for d in drafts],
                    "generated_at": datetime.now(tz=timezone.utc).isoformat(),
                    "source_jsonl": str(jsonl_path),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        md_path.write_text(_render_markdown(stats, drafts), encoding="utf-8")
    except OSError as exc:
        raise ReportBundleError(f"写报告失败：{exc}") from exc

    _LOG.info(
        "report: period=%s total=%d drafts=%d → %s",
        period,
        stats.total_records,
        len(drafts),
        out_dir,
    )

    return ReportBundle(
        html_path=html_path,
        json_path=json_path,
        markdown_path=md_path,
        stats=stats,
        appeal_drafts=drafts,
    )


def _build_stats_with_top_n(
    records: list[dict[str, Any]], period: str, top_n: int
) -> ReportStats:
    """带自定义 top_n 的 stats 聚合（内部辅助）。"""

    # 复用 _build_stats 的核心字段，但 top_agents 用自定义 N
    base = _build_stats(records, period)
    top_agents, unique_agents = _compute_top_agents(records, top_n=top_n)
    return ReportStats(
        period=base.period,
        total_records=base.total_records,
        action_distribution=base.action_distribution,
        verdict_distribution=base.verdict_distribution,
        verdict_percent=base.verdict_percent,
        signature_valid_dist=base.signature_valid_dist,
        top_agents=top_agents,
        unique_agents=unique_agents,
        prompt_hash_changes=base.prompt_hash_changes,
        unique_prompt_hashes=base.unique_prompt_hashes,
        first_timestamp=base.first_timestamp,
        last_timestamp=base.last_timestamp,
    )


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


__all__ = [
    "ReportError",
    "ReportConfigError",
    "ReportInputError",
    "ReportBundleError",
    "ReportStats",
    "AppealDraftItem",
    "ReportBundle",
    "DEFAULT_TOP_N_AGENTS",
    "generate_monthly_report",
]
