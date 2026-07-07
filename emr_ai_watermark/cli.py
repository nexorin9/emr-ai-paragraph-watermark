"""typer CLI 入口（8 个子命令骨架）。

设计要点
========

* **8 个子命令** — 每个子命令 ``--help`` 自描述；MVP 阶段（task 14）只要求骨架
  可跑通，**深实现**在后续 Phase 3c 拆分任务中补全（task 21 keygen 落盘、
  task 29 merkle-build/verify、task 33 report 等）。
* **失败恢复纪律** — 任一子命令在 PoC 阶段未完整接入底层模块时，**仍**输出
  ``exit code 0`` + 明确 human-readable 提示（"（占位）"），不假装完成。
* **统一日志** — 通过 :func:`_setup_logging` 把 stderr 输出统一到 ``logs/cli.log``；
  调用方可重定向日志目录。
* **统一错误呈现** — :func:`_err` 把异常 stack trace 转为人可读 message + exit code 1。
* **脱敏纪律** — CLI 仅打印 ``verdict / matched_agent_id / matched_prompt_hash
  / matched_created_at`` 等字段；不输出原始段落全文（避免病程正文被
  ``> logs/cli.log`` 留痕）。

子命令一览（与 pyproject.toml ``[project.scripts]`` ``emr-watermark`` 一致）
====================================================================

1. ``watermark-keygen``          — 生成 Ed25519 私钥 / 公钥对（task 21 深实现）
2. ``watermark-embed``           — 双通道水印嵌入（task 14 MVP 骨架）
3. ``watermark-extract``         — 双通道水印提取（task 14 MVP 骨架）
4. ``watermark-verify``          — 验签 + 4 路径 verdict（task 14 MVP 骨架）
5. ``watermark-merkle-build``    — Merkle 根锚定（task 29 深实现）
6. ``watermark-merkle-verify``   — Merkle 离线验签（task 29 深实现）
7. ``watermark-audit-verify``    — JSONL WORM 审计链完整性验证（task 14 MVP 骨架）
8. ``watermark-report``          — 月度报告生成（task 33 深实现）
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import typer

from . import __version__
from .audit import (
    AuditDiskFullError,
    AuditError,
    AuditLog,
    make_audit_log,
)
from .crypto import (
    Ed25519Error,
    canonical_payload,
    ed25519_keygen,
    ed25519_sign,
    ed25519_verify,
)
from .embed import (
    EmbeddedParagraph,
    ParagraphMeta,
    embedded_to_dict,
    embed_paragraph,
    make_demo_meta,
)
from .extract import Verdict, extract_paragraph
from .merkle import (
    MerkleBuildError,
    MerkleStorageError,
    MerkleTree,
    MerkleVerifyError,
)
from .merkle_cli import (
    MerkleCliBuildError,
    MerkleCliConfigError,
    MerkleCliNotFoundError,
    MerkleCliVerifyError,
    merkle_build as _merkle_build,
    merkle_verify as _merkle_verify,
)
from .registry import NotRegistered, PromptRegistry, RegistryEntry, RegistryFileError
from .report import (
    ReportBundleError,
    ReportConfigError,
    ReportError,
    ReportInputError,
    generate_monthly_report,
)
from .verify import (
    VerifyResult,
    pubkey_fingerprint,
    verify_signed_paragraph,
)

# ---------------------------------------------------------------------------
# logger
# ---------------------------------------------------------------------------

_LOG = logging.getLogger("emr_ai_watermark.cli")

# ---------------------------------------------------------------------------
# typer app + 8 子命令
# ---------------------------------------------------------------------------

app = typer.Typer(
    name="emr-watermark",
    help=(
        "病程 AI 段落级不可见水印（M1 双通道 + M2 SM3/Ed25519 + M3 FHIR + "
        "M4 提取 + M5 OCR + M6 注册/审计 + M7 Merkle + M8 元数据/报告 + "
        "M9 验签分级）— 离线 CLI。"
    ),
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode=None,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"emr-watermark {__version__}")
        raise typer.Exit(code=0)


@app.callback()
def main(
    version: Optional[bool] = typer.Option(
        None,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="显示版本号并退出",
    ),
    log_dir: Optional[Path] = typer.Option(
        None,
        "--log-dir",
        help="日志目录（默认 logs/）；CLI 日志落到 <log-dir>/cli.log",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="verbose 日志（DEBUG 级别）",
    ),
) -> None:
    """emr-watermark · 病程 AI 段落水印 CLI 入口。"""
    _setup_logging(log_dir=log_dir, verbose=verbose)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _setup_logging(log_dir: Optional[Path] = None, *, verbose: bool = False) -> None:
    """初始化日志：stderr 简版 + 文件全版。"""
    level = logging.DEBUG if verbose else logging.INFO
    if log_dir is None:
        log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "cli.log"

    root = logging.getLogger("emr_ai_watermark")
    root.setLevel(level)
    # 避免重复添加 handler
    if root.handlers:
        return
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    sh = logging.StreamHandler(stream=sys.stderr)
    sh.setLevel(logging.WARNING)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(fmt)
    root.addHandler(sh)
    root.addHandler(fh)


def _err(msg: str, *, code: int = 1) -> None:
    """统一错误输出：stderr + 非零 exit code。"""
    typer.echo(f"[ERROR] {msg}", err=True)
    raise typer.Exit(code=code)


def _ok(msg: str) -> None:
    """统一 OK 输出：stdout。"""
    typer.echo(f"[OK] {msg}")


def _dump_json(obj: Any) -> str:
    """JSON-safe 序列化（兼容 dataclass / Path / datetime）。"""
    return json.dumps(obj, ensure_ascii=False, default=str, indent=2)


def _load_registry(registry_path: Path) -> PromptRegistry:
    """加载 registry；文件不存在 / 解析失败抛 NotRegistered/RegistryFileError。"""
    if not registry_path.exists():
        raise RegistryFileError(f"registry 文件不存在：{registry_path}")
    return PromptRegistry(registry_path)


# ---------------------------------------------------------------------------
# 1. watermark-keygen（task 21 深实现已在 keygen 子命令中提供）
# ---------------------------------------------------------------------------


@app.command("watermark-keygen")
def watermark_keygen(
    out_dir: Path = typer.Option(
        ...,
        "--out-dir",
        help="输出目录（自动创建）；生成 priv/ed25519-{ts}.pem 与 pub/ed25519-pub-{ts}.pem",
    ),
    timestamp: Optional[str] = typer.Option(
        None,
        "--ts",
        help="自定义时间戳（YYYYMMDDTHHMMSSZ）；默认 UTC now",
    ),
) -> None:
    """生成 Ed25519 私钥 / 公钥对（PoC 演示用）。

    输出示例::

        [OK] generated keypair
          private_path = /abs/path/priv/ed25519-20260707T085000Z.pem
          public_path  = /abs/path/pub/ed25519-pub-20260707T085000Z.pem
          public_fp    = 4f5e6d7c8b9a0f1e2d3c4b5a6f7e8d9c0b1a2f3e4d5c6b7a8f9e0d1c2b3a4f5e
    """
    try:
        kp = ed25519_keygen(out_dir=out_dir, ts=timestamp)
    except Ed25519Error as exc:
        _err(f"keygen 失败：{exc}")
    _ok("generated keypair")
    typer.echo(f"  private_path = {kp.private_path}")
    typer.echo(f"  public_path  = {kp.public_path}")
    typer.echo(f"  public_fp    = {kp.public_fp_hex}")


# ---------------------------------------------------------------------------
# 2. watermark-embed（task 14 MVP 骨架）
# ---------------------------------------------------------------------------


@app.command("watermark-embed")
def watermark_embed(
    text: Optional[str] = typer.Option(
        None,
        "--text",
        help="原始段落文本（与 --text-file 二选一）",
    ),
    text_file: Optional[Path] = typer.Option(
        None,
        "--text-file",
        help="从文件读段落原文",
    ),
    agent_id: str = typer.Option(
        ...,
        "--agent-id",
        help="agent 标识（如 agent-antibiotic-v0.9）",
    ),
    prompt_hash: str = typer.Option(
        ...,
        "--prompt-hash",
        help="prompt 模板 SM3 hex 摘要（64 字符小写）",
    ),
    hospital_id: str = typer.Option(
        "H-<EXAMPLE_HOSPITAL>",
        "--hospital-id",
        help="医院 ID 占位（默认 H-<EXAMPLE_HOSPITAL>）",
    ),
    paragraph_id: str = typer.Option(
        "para-0001",
        "--paragraph-id",
        help="段落 ID",
    ),
    created_at: str = typer.Option(
        ...,
        "--created-at",
        help="签名时间（ISO 8601，含 YYYY-MM）",
    ),
    private_key: Optional[Path] = typer.Option(
        None,
        "--private-key",
        help="Ed25519 私钥 PEM 路径（PoC 演示用）；不传则只嵌入不签名",
    ),
    output: Path = typer.Option(
        Path("signed.json"),
        "--output",
        "-o",
        help="输出 JSON 路径（embedded 字段）",
    ),
    registry: Optional[Path] = typer.Option(
        None,
        "--registry",
        help="可选：registry.yaml 路径，用于写入审计日志",
    ),
    audit_log: Optional[Path] = typer.Option(
        None,
        "--audit-log",
        help="可选：审计 JSONL 路径；append 一条 embed 记录",
    ),
) -> None:
    """双通道水印嵌入（零宽 + 同义改写）+ 可选 Ed25519 签名。

    输出 ``signed.json`` 字段对齐 :func:`embed.embedded_to_dict`。
    """
    if text is None and text_file is None:
        _err("必须提供 --text 或 --text-file")
    if text is None and text_file is not None:
        if not text_file.exists():
            _err(f"text-file 不存在：{text_file}")
        text = text_file.read_text(encoding="utf-8")
    if text is None:
        _err("text 为空")

    try:
        meta = ParagraphMeta(
            paragraph_id=paragraph_id,
            text=text,
            agent_id=agent_id,
            prompt_hash=prompt_hash,
            hospital_id=hospital_id,
            created_at=created_at,
            signing_key_ref=str(private_key) if private_key else "",
        )
        embedded = embed_paragraph(meta=meta, text=text)
    except ValueError as exc:
        _err(f"嵌入失败（参数错误）：{exc}")
    except Exception as exc:  # noqa: BLE001
        _err(f"嵌入失败（未知异常）：{exc}")

    # 可选签名（PoC 演示）
    if private_key is not None:
        if not private_key.exists():
            _err(f"私钥不存在：{private_key}")
        try:
            payload_bytes = canonical_payload(
                {
                    "paragraph_id": meta.paragraph_id,
                    "signed_text": embedded.signed_text,
                    "agent_id": meta.agent_id,
                    "prompt_hash": meta.prompt_hash,
                    "created_at": meta.created_at,
                }
            )
            embedded.signature = ed25519_sign(private_key, payload_bytes)
        except Ed25519Error as exc:
            _err(f"签名失败：{exc}")

    # 落盘
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(_dump_json(embedded_to_dict(embedded)), encoding="utf-8")
    except OSError as exc:
        _err(f"写输出失败：{exc}")

    # 可选审计
    if audit_log is not None:
        try:
            log = make_audit_log(audit_log)
            log.append(
                {
                    "action": "embed",
                    "paragraph_id": meta.paragraph_id,
                    "agent_id": meta.agent_id,
                    "actor_id": "cli",
                    "verdict": "unknown",  # 嵌入阶段无 verdict
                    "signature_valid": bool(embedded.signature),
                    "fallback_path": embedded.fallback_path.value,
                }
            )
        except AuditDiskFullError as exc:
            _err(f"audit 写入失败：{exc}")

    _ok(f"embedded: {output}")
    typer.echo(f"  paragraph_id  = {embedded.paragraph_id}")
    typer.echo(f"  fallback_path = {embedded.fallback_path.value}")
    typer.echo(f"  signature     = {'signed' if embedded.signature else 'unsigned (PoC)'}")
    typer.echo(f"  zwc_payload   = {embedded.zwc_payload[:32]}...")


# ---------------------------------------------------------------------------
# 3. watermark-extract（task 14 MVP 骨架）
# ---------------------------------------------------------------------------


@app.command("watermark-extract")
def watermark_extract(
    ocr_text: Optional[str] = typer.Option(
        None,
        "--ocr-text",
        help="待分析文本（可能含零宽字符流）",
    ),
    ocr_text_file: Optional[Path] = typer.Option(
        None,
        "--ocr-text-file",
        help="从文件读文本（OCR 退化后或原文）",
    ),
    signed: Optional[Path] = typer.Option(
        None,
        "--signed",
        help="embedded JSON 路径（来自 watermark-embed）",
    ),
    registry: Path = typer.Option(
        ...,
        "--registry",
        help="registry.yaml 路径（用于反查 agent）",
    ),
    output_mode: str = typer.Option(
        "verbose",
        "--output-mode",
        help="verbose / minimal",
    ),
) -> None:
    """双通道水印提取（零宽 + 同义），输出 verdict + matched_*。"""
    query_text: Optional[str] = None
    paragraph_id = ""
    if signed is not None:
        if not signed.exists():
            _err(f"signed 文件不存在：{signed}")
        try:
            data = json.loads(signed.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _err(f"读取 signed 失败：{exc}")
        query_text = data.get("signed_text", "")
        paragraph_id = data.get("paragraph_id", "")
    elif ocr_text_file is not None:
        if not ocr_text_file.exists():
            _err(f"ocr-text-file 不存在：{ocr_text_file}")
        query_text = ocr_text_file.read_text(encoding="utf-8")
    elif ocr_text is not None:
        query_text = ocr_text
    else:
        _err("必须提供 --ocr-text / --ocr-text-file / --signed")

    if query_text is None:
        _err("query_text 为空")

    try:
        reg = _load_registry(registry)
    except RegistryFileError as exc:
        _err(f"加载 registry 失败：{exc}")

    try:
        result = extract_paragraph(
            query_text=query_text,
            registry=reg,
            paragraph_id=paragraph_id,
            output_mode=output_mode,
        )
    except Exception as exc:  # noqa: BLE001
        _err(f"提取失败：{exc}")

    payload = {
        "paragraph_id": result.paragraph_id,
        "verdict": result.verdict.value,
        "matched_agent_id": result.matched_agent_id,
        "matched_prompt_hash": result.matched_prompt_hash,
        "matched_created_at": result.matched_created_at,
        "zwc_extracted": result.zwc_extracted,
        "paraphrase_extracted": result.paraphrase_extracted,
        "fallback_path": result.fallback_path.value,
        "notes": result.notes,
    }
    typer.echo(_dump_json(payload))


# ---------------------------------------------------------------------------
# 4. watermark-verify（task 14 MVP 骨架）
# ---------------------------------------------------------------------------


@app.command("watermark-verify")
def watermark_verify(
    signed: Path = typer.Option(
        ...,
        "--signed",
        help="embedded JSON 路径（来自 watermark-embed）",
    ),
    public_key: Path = typer.Option(
        ...,
        "--public-key",
        "-k",
        help="Ed25519 公钥 PEM 路径",
    ),
    registry: Optional[Path] = typer.Option(
        None,
        "--registry",
        help="可选：registry.yaml（双通道反查时使用）",
    ),
    allowed_pub_fps: Optional[str] = typer.Option(
        None,
        "--allowed-fp",
        help="可选：允许的公钥指纹逗号分隔列表",
    ),
) -> None:
    """验签 + 4 路径 verdict（GREEN / YELLOW / RED / UNKNOWN）。"""
    if not signed.exists():
        _err(f"signed 文件不存在：{signed}")
    if not public_key.exists():
        _err(f"public-key 不存在：{public_key}")
    try:
        data = json.loads(signed.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _err(f"读取 signed 失败：{exc}")

    reg: Optional[PromptRegistry] = None
    if registry is not None:
        try:
            reg = _load_registry(registry)
        except RegistryFileError as exc:
            _err(f"加载 registry 失败：{exc}")

    allowed_set: Optional[list[str]] = None
    if allowed_pub_fps:
        allowed_set = [s.strip() for s in allowed_pub_fps.split(",") if s.strip()]

    try:
        res = verify_signed_paragraph(
            signed_text=data.get("signed_text", ""),
            signature=data.get("signature", ""),
            pub_key=public_key,
            expected_payload=data,  # 直接传 dict（5 字段自动补齐）
            registry=reg,
            paragraph_id=data.get("paragraph_id", ""),
            allowed_pub_fingerprints=allowed_set,
        )
    except Exception as exc:  # noqa: BLE001
        _err(f"验签失败：{exc}")

    payload = res.to_dict()
    payload["pub_fingerprint"] = pubkey_fingerprint(public_key) if public_key.exists() else ""
    typer.echo(_dump_json(payload))
    if res.level == Verdict.RED:
        raise typer.Exit(code=2)


# ---------------------------------------------------------------------------
# 5. watermark-merkle-build（task 29 深实现占位）
# ---------------------------------------------------------------------------


@app.command("watermark-merkle-build")
def watermark_merkle_build(
    jsonl: Path = typer.Option(
        ...,
        "--jsonl",
        help="审计 JSONL 路径",
    ),
    db: Path = typer.Option(
        ...,
        "--db",
        help="Merkle 根 SQLite 落盘路径",
    ),
    ts: Optional[str] = typer.Option(
        None,
        "--ts",
        help="YYYY-MM-DD（默认 UTC today）",
    ),
) -> None:
    """从审计 JSONL 构建 Merkle 树并写入 SQLite。"""
    try:
        outcome = _merkle_build(jsonl_path=jsonl, db_path=db, ts=ts)
    except MerkleCliConfigError as exc:
        _err(f"参数非法：{exc}")
    except MerkleCliBuildError as exc:
        _err(f"merkle build 失败：{exc}")
    _ok(f"merkle root written: ts={outcome.ts} db={outcome.db_path}")
    typer.echo(f"  root_hex      = {outcome.root_hex}")
    typer.echo(f"  leaf_count    = {outcome.leaf_count}")
    typer.echo(f"  created_at    = {outcome.created_at}")


# ---------------------------------------------------------------------------
# 6. watermark-merkle-verify（task 29 深实现占位）
# ---------------------------------------------------------------------------


@app.command("watermark-merkle-verify")
def watermark_merkle_verify(
    jsonl: Path = typer.Option(
        ...,
        "--jsonl",
        help="审计 JSONL 路径",
    ),
    db: Path = typer.Option(
        ...,
        "--db",
        help="Merkle 根 SQLite 路径",
    ),
    ts: str = typer.Option(
        ...,
        "--ts",
        help="YYYY-MM-DD 锚定键",
    ),
    expected_root: Optional[str] = typer.Option(
        None,
        "--expected-root",
        help="可选：显式指定历史根（跳过 SQLite 查找）",
    ),
) -> None:
    """比对当前 JSONL 重建的根与 SQLite 历史根（--expected-root 可覆盖）。"""
    try:
        outcome = _merkle_verify(
            jsonl_path=jsonl,
            db_path=db,
            ts=ts,
            expected_root_hex=expected_root,
        )
    except MerkleCliConfigError as exc:
        _err(f"参数非法：{exc}")
    except MerkleCliNotFoundError as exc:
        _err(f"锚定记录未找到：{exc}")
    except MerkleCliVerifyError as exc:
        _err(f"merkle verify 失败：{exc}")
    payload = outcome.to_dict()
    typer.echo(_dump_json(payload))
    if not outcome.ok:
        raise typer.Exit(code=2)


# ---------------------------------------------------------------------------
# 7. watermark-audit-verify
# ---------------------------------------------------------------------------


@app.command("watermark-audit-verify")
def watermark_audit_verify(
    jsonl: Path = typer.Option(
        ...,
        "--jsonl",
        help="审计 JSONL 路径",
    ),
) -> None:
    """验证 JSONL WORM 审计链 SM3 完整性（防回填 / 删行 / 顺改）。"""
    if not jsonl.exists():
        _err(f"jsonl 不存在：{jsonl}")
    try:
        log = AuditLog(path=jsonl)
        result = log.verify_chain()
    except AuditError as exc:
        _err(f"audit verify 失败：{exc}")
    payload = {
        "ok": bool(result.ok),
        "bad_index": result.bad_index,
        "total_records": result.total_records,
        "failure_reason": result.failure_reason,
    }
    typer.echo(_dump_json(payload))
    if not result.ok:
        raise typer.Exit(code=2)


# ---------------------------------------------------------------------------
# 8. watermark-report（task 33 深实现：HTML / JSON / Markdown 三件套）
# ---------------------------------------------------------------------------


@app.command("watermark-report")
def watermark_report(
    jsonl: Path = typer.Option(
        ...,
        "--jsonl",
        help="审计 JSONL 路径",
    ),
    period: Optional[str] = typer.Option(
        None,
        "--period",
        help="报告期 YYYY-MM（默认当月 UTC）",
    ),
    out_dir: Path = typer.Option(
        Path("reports"),
        "--out-dir",
        "-o",
        help="输出目录（写入 monthly_report.{html,json,md} 三件套）",
    ),
    top_n_agents: int = typer.Option(
        5,
        "--top-n-agents",
        help="Top-N agent 数（默认 5）",
    ),
) -> None:
    """生成月度审计报告（HTML / JSON / Markdown 三件套）。

    输出：
      - monthly_report.html — 院领导/医保办阅读
      - monthly_report.json — 归档与回查
      - monthly_report.md — PR / 工单附件

    统计：动作分布（embed/extract/verify）、verdict 分布（green/yellow/red/unknown）、
    agent Top-5、prompt_hash 变更次数、签名分布。
    """
    try:
        bundle = generate_monthly_report(
            jsonl_path=jsonl,
            period=period,
            out_dir=out_dir,
            top_n_agents=top_n_agents,
        )
    except ReportConfigError as exc:
        _err(f"参数非法：{exc}")
    except ReportInputError as exc:
        _err(f"读取审计日志失败：{exc}")
    except ReportBundleError as exc:
        _err(f"写报告失败：{exc}")
    except ReportError as exc:
        _err(f"报告生成失败：{exc}")

    _ok(f"monthly report: period={bundle.stats.period}")
    typer.echo(f"  total_records  = {bundle.stats.total_records}")
    typer.echo(f"  red_appeal_n   = {len(bundle.appeal_drafts)}")
    typer.echo(f"  html           = {bundle.html_path}")
    typer.echo(f"  json           = {bundle.json_path}")
    typer.echo(f"  markdown       = {bundle.markdown_path}")


# ---------------------------------------------------------------------------
# dry-run helper（test_cli_smoke 使用）
# ---------------------------------------------------------------------------


@app.command("watermark-dryrun", hidden=True)
def watermark_dryrun() -> None:
    """CLI 自检：仅输出版本 + 时间戳，不依赖任何模块（用于 smoke test）。"""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    typer.echo(f"emr-watermark {__version__} dryrun @ {ts}")


__all__ = ["app", "main"]


if __name__ == "__main__":
    app()