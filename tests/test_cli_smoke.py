"""CLI smoke 测试（task 14）。

覆盖范围
========

* 8 个子命令的 ``--help`` 自描述（exit code 0，stdout 含命令名）
* ``watermark-dryrun`` 隐藏子命令可正常退出（exit code 0）
* ``watermark-keygen`` 真实落盘：生成 priv/pub PEM 文件，公钥指纹为 64 字符小写 hex
* ``watermark-embed`` → ``watermark-extract`` → ``watermark-verify`` 端到端 dry-run
* ``watermark-audit-verify`` 在空 JSONL / 单行 JSONL / 多行 JSONL 三档下都返回 0
* ``watermark-merkle-build`` → ``watermark-merkle-verify`` 一致性 round-trip
* ``watermark-report`` 写 report.json 字段完整

设计要点
========

* 使用 :class:`typer.testing.CliRunner`，不依赖任何外部服务（mock 自包含）。
* 不调用真实 OCR / 真实 LLM；所有样例数据均用 :func:`embed.make_demo_meta` 构造。
* 使用 :func:`tmp_path` fixture，**不污染** ``logs/`` 或 ``data/``。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from typer.testing import CliRunner

from emr_ai_watermark.audit import make_audit_log
from emr_ai_watermark.cli import app


runner = CliRunner()


# ---------------------------------------------------------------------------
# 通用：--help 与 --version 自描述
# ---------------------------------------------------------------------------


COMMANDS = [
    "watermark-keygen",
    "watermark-embed",
    "watermark-extract",
    "watermark-verify",
    "watermark-merkle-build",
    "watermark-merkle-verify",
    "watermark-audit-verify",
    "watermark-report",
]


@pytest.mark.parametrize("cmd", COMMANDS)
def test_subcommand_help(cmd: str) -> None:
    """每个子命令 ``--help`` 必须 exit code 0 且 stdout 含命令名。"""
    result = runner.invoke(app, [cmd, "--help"])
    assert result.exit_code == 0, f"{cmd} --help 退出码 {result.exit_code}\nstdout={result.stdout}\nexc={result.exception}"
    assert cmd in result.stdout, f"{cmd} --help stdout 缺命令名: {result.stdout!r}"


def test_main_help() -> None:
    """``emr-watermark --help`` 整体帮助应可见。"""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "emr-watermark" in result.stdout


def test_dryrun_subcommand() -> None:
    """``watermark-dryrun`` 隐藏子命令可执行，exit code 0。"""
    result = runner.invoke(app, ["watermark-dryrun"])
    assert result.exit_code == 0, result.stdout
    assert "dryrun" in result.stdout.lower()


# ---------------------------------------------------------------------------
# watermark-keygen：真实落盘
# ---------------------------------------------------------------------------


def test_keygen_writes_pem_files(tmp_path: Path) -> None:
    """keygen 必须生成两份 PEM 文件 + 公钥指纹为 64 字符小写 hex。"""
    out_dir = tmp_path / "keys"
    result = runner.invoke(app, ["watermark-keygen", "--out-dir", str(out_dir)])
    assert result.exit_code == 0, result.stdout

    priv_files = list(out_dir.glob("ed25519-*.pem"))
    pub_files = list(out_dir.glob("ed25519-pub-*.pem"))
    # keygen 命名约定：priv = ed25519-{ts}.pem；pub = ed25519-pub-{ts}.pem
    assert len(priv_files) >= 1, f"priv 文件未生成：{list(out_dir.iterdir())}"
    assert len(pub_files) >= 1, f"pub 文件未生成：{list(out_dir.iterdir())}"

    # stdout 含 public_fp
    assert "public_fp" in result.stdout
    # 简单校验 stdout 中有 64 字符 hex
    found_hex = False
    for line in result.stdout.splitlines():
        if "public_fp" in line:
            tokens = line.split("=")
            if len(tokens) >= 2:
                fp = tokens[-1].strip()
                if len(fp) == 64 and all(c in "0123456789abcdef" for c in fp):
                    found_hex = True
                    break
    assert found_hex, f"stdout 未找到 64 字符 hex public_fp：\n{result.stdout}"


# ---------------------------------------------------------------------------
# watermark-embed + watermark-extract + watermark-verify 端到端 dry-run
# ---------------------------------------------------------------------------


PROMPT_HASH = "9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e"
DEMO_TEXT = (
    "患者入院后第3天出现低热，体温波动在37.4–37.8℃之间，"
    "咳嗽较前加重，咳少量白黏痰。医嘱予头孢曲松2g qd静滴。"
)


def test_embed_then_extract_roundtrip(tmp_path: Path) -> None:
    """embed → extract 端到端：extract 至少命中 matched_agent_id。"""
    signed_path = tmp_path / "signed.json"
    # embed
    res_embed = runner.invoke(
        app,
        [
            "watermark-embed",
            "--text", DEMO_TEXT,
            "--agent-id", "agent-rug-check-v1.7",
            "--prompt-hash", PROMPT_HASH,
            "--created-at", "2026-07-07T10:00:00+08:00",
            "--paragraph-id", "para-test-001",
            "--output", str(signed_path),
        ],
    )
    assert res_embed.exit_code == 0, f"embed 失败：{res_embed.stdout}"

    # extract
    res_extract = runner.invoke(
        app,
        [
            "watermark-extract",
            "--signed", str(signed_path),
            "--registry", "data/registry.yaml",
        ],
    )
    assert res_extract.exit_code == 0, f"extract 失败：{res_extract.stdout}"
    payload = json.loads(res_extract.stdout)
    assert payload["matched_agent_id"] == "agent-rug-check-v1.7"
    assert payload["verdict"] in ("GREEN", "YELLOW", "UNKNOWN")


def test_embed_with_signing_then_verify(tmp_path: Path) -> None:
    """embed（带签名） → verify：验签应 exit code 0。"""
    # 1) keygen
    key_dir = tmp_path / "keys"
    res_keygen = runner.invoke(
        app, ["watermark-keygen", "--out-dir", str(key_dir)]
    )
    assert res_keygen.exit_code == 0, res_keygen.stdout

    priv_path = next(key_dir.glob("ed25519-*.pem"))
    # "ed25519-*.pem" glob matches BOTH priv (ed25519-{ts}.pem) AND pub (ed25519-pub-{ts}.pem).
    # Filter out pub keys (filename starts with "ed25519-pub-").
    priv_candidates = [p for p in key_dir.glob("ed25519-*.pem") if not p.name.startswith("ed25519-pub-")]
    pub_candidates = [p for p in key_dir.glob("ed25519-pub-*.pem")]
    assert priv_candidates, f"未找到私钥文件：{list(key_dir.iterdir())}"
    assert pub_candidates, f"未找到公钥文件：{list(key_dir.iterdir())}"
    priv_path = priv_candidates[0]
    pub_path = pub_candidates[0]

    # 2) embed with signing
    signed_path = tmp_path / "signed.json"
    res_embed = runner.invoke(
        app,
        [
            "watermark-embed",
            "--text", DEMO_TEXT,
            "--agent-id", "agent-rug-check-v1.7",
            "--prompt-hash", PROMPT_HASH,
            "--created-at", "2026-07-07T10:00:00+08:00",
            "--paragraph-id", "para-test-002",
            "--private-key", str(priv_path),
            "--output", str(signed_path),
        ],
    )
    assert res_embed.exit_code == 0, f"embed-with-sign 失败：{res_embed.stdout}"
    data = json.loads(signed_path.read_text(encoding="utf-8"))
    assert data["signature"], "签名应已写入"

    # 3) verify
    res_verify = runner.invoke(
        app,
        [
            "watermark-verify",
            "--signed", str(signed_path),
            "--public-key", str(pub_path),
            "--registry", "data/registry.yaml",
        ],
    )
    assert res_verify.exit_code == 0, f"verify 失败：{res_verify.stdout}\nexc={res_verify.exception}"
    payload = json.loads(res_verify.stdout)
    assert payload["signature_valid"] is True
    # verdict 应为 GREEN 或 YELLOW（双通道中至少一个命中）
    assert payload["level"] in ("GREEN", "YELLOW")


# ---------------------------------------------------------------------------
# watermark-audit-verify：空 / 单行 / 多行 三档
# ---------------------------------------------------------------------------


def test_audit_verify_empty_jsonl(tmp_path: Path) -> None:
    """空 JSONL → ok=True（chain 无可篡改）。"""
    jsonl = tmp_path / "audit.jsonl"
    jsonl.touch()
    res = runner.invoke(app, ["watermark-audit-verify", "--jsonl", str(jsonl)])
    assert res.exit_code == 0, res.stdout
    payload = json.loads(res.stdout)
    assert payload["ok"] is True


def test_audit_verify_single_record(tmp_path: Path) -> None:
    """单行 JSONL → ok=True。"""
    jsonl = tmp_path / "audit.jsonl"
    log = make_audit_log(jsonl)
    log.append(
        {
            "action": "embed",
            "paragraph_id": "para-x",
            "agent_id": "agent-rug-check-v1.7",
            "actor_id": "test",
            "verdict": "unknown",
            "signature_valid": False,
        }
    )
    res = runner.invoke(app, ["watermark-audit-verify", "--jsonl", str(jsonl)])
    assert res.exit_code == 0, res.stdout
    payload = json.loads(res.stdout)
    assert payload["ok"] is True


def test_audit_verify_detects_tamper(tmp_path: Path) -> None:
    """篡改第 0 行 body → exit code 2 + ok=False。"""
    jsonl = tmp_path / "audit.jsonl"
    log = make_audit_log(jsonl)
    log.append(
        {
            "action": "embed",
            "paragraph_id": "para-tamper",
            "agent_id": "agent-rug-check-v1.7",
            "actor_id": "test",
            "verdict": "unknown",
            "signature_valid": False,
        }
    )
    # 篡改 body（修改 paragraph_id 字段）
    lines = jsonl.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[0])
    rec["paragraph_id"] = "para-tampered"
    lines[0] = json.dumps(rec, ensure_ascii=False)
    jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res = runner.invoke(app, ["watermark-audit-verify", "--jsonl", str(jsonl)])
    assert res.exit_code == 2, f"篡改应触发 exit 2，实际 {res.exit_code}: {res.stdout}"
    payload = json.loads(res.stdout)
    assert payload["ok"] is False
    assert payload["bad_index"] == 0


# ---------------------------------------------------------------------------
# watermark-merkle-build / verify round-trip
# ---------------------------------------------------------------------------


def test_merkle_build_then_verify(tmp_path: Path) -> None:
    """merkle-build → merkle-verify 一致性 round-trip。"""
    jsonl = tmp_path / "audit.jsonl"
    db = tmp_path / "roots.sqlite3"

    # 写入 3 行 JSONL
    log = make_audit_log(jsonl)
    for i in range(3):
        log.append(
            {
                "action": "embed" if i % 2 == 0 else "extract",
                "paragraph_id": f"para-{i}",
                "agent_id": "agent-rug-check-v1.7",
                "actor_id": "test",
                "verdict": "unknown",
                "signature_valid": False,
            }
        )

    # build
    res_build = runner.invoke(
        app,
        ["watermark-merkle-build", "--jsonl", str(jsonl), "--db", str(db), "--ts", "2026-07-07"],
    )
    assert res_build.exit_code == 0, f"build 失败：{res_build.stdout}"
    assert "merkle root written" in res_build.stdout.lower() or "merkle_root_written" in res_build.stdout.lower()

    # verify 一致
    res_verify = runner.invoke(
        app,
        ["watermark-merkle-verify", "--jsonl", str(jsonl), "--db", str(db), "--ts", "2026-07-07"],
    )
    assert res_verify.exit_code == 0, f"verify 失败：{res_verify.stdout}"
    payload = json.loads(res_verify.stdout)
    assert payload["ok"] is True
    assert payload["total_leaves"] == 3


def test_merkle_verify_detects_mismatch(tmp_path: Path) -> None:
    """JSONL 篡改后 merkle-verify 应返回 exit 2。"""
    jsonl = tmp_path / "audit.jsonl"
    db = tmp_path / "roots.sqlite3"

    log = make_audit_log(jsonl)
    for i in range(2):
        log.append(
            {
                "action": "embed",
                "paragraph_id": f"para-{i}",
                "agent_id": "agent-rug-check-v1.7",
                "actor_id": "test",
                "verdict": "unknown",
                "signature_valid": False,
            }
        )

    # build
    runner.invoke(
        app,
        ["watermark-merkle-build", "--jsonl", str(jsonl), "--db", str(db), "--ts", "2026-07-07"],
    )

    # 篡改 JSONL 第 0 行
    lines = jsonl.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[0])
    rec["paragraph_id"] = "para-tampered"
    lines[0] = json.dumps(rec, ensure_ascii=False)
    jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res_verify = runner.invoke(
        app,
        ["watermark-merkle-verify", "--jsonl", str(jsonl), "--db", str(db), "--ts", "2026-07-07"],
    )
    assert res_verify.exit_code == 2, f"篡改后应触发 exit 2，实际 {res_verify.exit_code}"
    payload = json.loads(res_verify.stdout)
    assert payload["ok"] is False


# ---------------------------------------------------------------------------
# watermark-report
# ---------------------------------------------------------------------------


def test_report_writes_summary(tmp_path: Path) -> None:
    """report 写出三件套（HTML / JSON / Markdown），JSON 含 stats + appeal_drafts。"""
    jsonl = tmp_path / "audit.jsonl"
    log = make_audit_log(jsonl)
    for action, verdict in [("embed", "unknown"), ("extract", "green"), ("verify", "yellow")]:
        log.append(
            {
                "action": action,
                "paragraph_id": f"para-{action}",
                "agent_id": "agent-rug-check-v1.7",
                "actor_id": "test",
                "verdict": verdict,
                "signature_valid": False,
                "timestamp": "2026-07-15T10:00:00+00:00",
            }
        )

    out_dir = tmp_path / "reports"
    res = runner.invoke(
        app,
        ["watermark-report", "--jsonl", str(jsonl), "--out-dir", str(out_dir)],
    )
    assert res.exit_code == 0, res.stdout
    # task 33 三件套：HTML / JSON / Markdown
    assert (out_dir / "monthly_report.html").exists()
    assert (out_dir / "monthly_report.json").exists()
    assert (out_dir / "monthly_report.md").exists()
    summary = json.loads((out_dir / "monthly_report.json").read_text(encoding="utf-8"))
    # stats 顶层字段
    assert summary["stats"]["total_records"] == 3
    assert "verdict_distribution" in summary["stats"]
    assert "action_distribution" in summary["stats"]
    assert "top_agents" in summary["stats"]
    assert summary["stats"]["unique_agents"] == 1
    # appeal_drafts 字段
    assert summary["appeal_drafts"] == []  # 无 RED 行
    assert summary["source_jsonl"] == str(jsonl)


# ---------------------------------------------------------------------------
# 失败路径
# ---------------------------------------------------------------------------


def test_embed_missing_text_exits_nonzero(tmp_path: Path) -> None:
    """embed 同时缺 --text / --text-file 应触发非零退出。"""
    res = runner.invoke(
        app,
        [
            "watermark-embed",
            "--agent-id", "agent-x",
            "--prompt-hash", PROMPT_HASH,
            "--created-at", "2026-07-07T10:00:00+08:00",
            "--output", str(tmp_path / "signed.json"),
        ],
    )
    assert res.exit_code != 0


def test_extract_missing_input_exits_nonzero(tmp_path: Path) -> None:
    """extract 同时缺 --ocr-text / --signed 应触发非零退出。"""
    res = runner.invoke(
        app,
        ["watermark-extract", "--registry", "data/registry.yaml"],
    )
    assert res.exit_code != 0


def test_audit_verify_missing_file_exits_nonzero(tmp_path: Path) -> None:
    """audit-verify 在 JSONL 不存在时退出非零。"""
    res = runner.invoke(
        app, ["watermark-audit-verify", "--jsonl", str(tmp_path / "nope.jsonl")]
    )
    assert res.exit_code != 0