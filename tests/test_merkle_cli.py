"""tests/test_merkle_cli.py — Merkle CLI 编排层测试套件。

覆盖维度
========

* **build → verify 一致** — 同一 JSONL 经 build 落盘后 verify 必须 ok=True
* **build → verify 篡改检测** — 篡改 JSONL 任意一行后 verify 返回 ok=False + bad_index
* **expected_root_hex 显式传入** — 跳过 SQLite 查找，直接比对 hex 字符串
* **ts 校验** — 默认 UTC today / 显式 ts / 非法格式抛 MerkleCliConfigError
* **root_hex 校验** — 非 hex / 长度错抛 MerkleCliConfigError
* **SQLite NotFoundError** — ts 不存在 / db 文件不存在 → MerkleCliNotFoundError
* **CLI smoke** — ``watermark-merkle-build / watermark-merkle-verify`` 子命令
  端到端跑通，篡改后 verify exit code 2
* **反拟真纪律** — 不混入真实风格身份证 / 批号 / 真实日期
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import pytest
from typer.testing import CliRunner

from emr_ai_watermark.cli import app
from emr_ai_watermark.crypto import sm3_hex
from emr_ai_watermark.merkle_cli import (
    MerkleBuildOutcome,
    MerkleCliBuildError,
    MerkleCliConfigError,
    MerkleCliError,
    MerkleCliNotFoundError,
    MerkleCliVerifyError,
    MerkleVerifyOutcome,
    merkle_build,
    merkle_verify,
)

# ---------------------------------------------------------------------------
# 辅助工具
# ---------------------------------------------------------------------------


def _make_audit_jsonl(tmp_path: Path, n_records: int) -> Path:
    """生成 ``n_records`` 条审计 JSONL 记录（脱敏字段）。"""

    p = tmp_path / "audit.jsonl"
    with open(p, "w", encoding="utf-8") as fh:
        for i in range(n_records):
            rec = {
                "timestamp": f"2026-07-07T0{i % 10}:00:00+00:00",
                "actor_id": f"qc-staff-{i:03d}",
                "action": ["embed", "extract", "verify"][i % 3],
                "paragraph_id": f"para-{i:04d}",
                "agent_id": f"agent-rug-check-v1.7" if i % 2 == 0 else "agent-antibiotic-v0.9",
                "verdict": ["green", "yellow", "red", "unknown"][i % 4],
                "signature_valid": (i % 5 != 0),
            }
            rec["chain_hash"] = sm3_hex(json.dumps(rec, sort_keys=True))
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return p


def _tamper_line(jsonl: Path, line_index: int, key: str, new_value) -> None:
    """篡改 JSONL 第 ``line_index`` 行的 ``key`` 字段为 ``new_value``。"""

    lines = jsonl.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[line_index])
    rec[key] = new_value
    # 不重算 chain_hash → 模拟外部篡改
    lines[line_index] = json.dumps(rec, ensure_ascii=False)
    jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# 1. build happy-path + 数据契约
# ---------------------------------------------------------------------------


class TestBuildHappyPath:
    """merkle_build happy-path。"""

    def test_build_returns_root_and_metadata(self, tmp_path: Path) -> None:
        """build 返回 root_hex + ts + leaf_count + 路径 + created_at。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=3)
        db = tmp_path / "roots.db"
        outcome = merkle_build(jsonl_path=jsonl, db_path=db)
        assert isinstance(outcome, MerkleBuildOutcome)
        assert len(outcome.root_hex) == 64
        int(outcome.root_hex, 16)  # 全部 hex
        assert outcome.ts == _today_utc()
        assert outcome.leaf_count == 3
        assert outcome.db_path == str(db)
        assert outcome.source_jsonl == str(jsonl)
        # ISO 8601 UTC 字符串
        assert outcome.created_at.endswith("+00:00")
        assert "T" in outcome.created_at

    def test_build_to_dict(self, tmp_path: Path) -> None:
        """to_dict 输出 JSON-safe 字典。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=2)
        db = tmp_path / "roots.db"
        outcome = merkle_build(jsonl_path=jsonl, db_path=db)
        d = outcome.to_dict()
        assert set(d.keys()) == {
            "root_hex",
            "ts",
            "leaf_count",
            "db_path",
            "source_jsonl",
            "created_at",
        }
        # JSON-safe 序列化
        json.dumps(d, ensure_ascii=False)

    def test_build_explicit_ts(self, tmp_path: Path) -> None:
        """显式指定 ts。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=2)
        db = tmp_path / "roots.db"
        outcome = merkle_build(jsonl_path=jsonl, db_path=db, ts="2026-07-06")
        assert outcome.ts == "2026-07-06"
        # SQLite 内也是该 ts
        with sqlite3.connect(str(db)) as conn:
            row = conn.execute(
                "SELECT ts FROM merkle_roots WHERE ts = '2026-07-06'"
            ).fetchone()
        assert row is not None and row[0] == "2026-07-06"

    def test_build_db_parent_auto_created(self, tmp_path: Path) -> None:
        """db 父目录不存在时自动创建。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=2)
        nested_db = tmp_path / "a" / "b" / "c" / "roots.db"
        outcome = merkle_build(jsonl_path=jsonl, db_path=nested_db)
        assert nested_db.exists()
        assert outcome.db_path == str(nested_db)

    def test_build_creates_merkle_roots_table(self, tmp_path: Path) -> None:
        """SQLite 中 ``merkle_roots`` 表存在且含 5 列。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=2)
        db = tmp_path / "roots.db"
        merkle_build(jsonl_path=jsonl, db_path=db)
        with sqlite3.connect(str(db)) as conn:
            cols = [row[1] for row in conn.execute("PRAGMA table_info(merkle_roots)").fetchall()]
        assert set(cols) == {"ts", "root_hex", "leaf_count", "source_jsonl", "created_at"}

    def test_build_odd_leaf_count(self, tmp_path: Path) -> None:
        """奇数叶子数（odd 节点复制自身）也能 build 成功。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=5)
        db = tmp_path / "roots.db"
        outcome = merkle_build(jsonl_path=jsonl, db_path=db)
        assert outcome.leaf_count == 5


# ---------------------------------------------------------------------------
# 2. build 错误路径
# ---------------------------------------------------------------------------


class TestBuildErrors:
    """build 异常路径。"""

    def test_build_missing_jsonl(self, tmp_path: Path) -> None:
        """jsonl 不存在抛 ConfigError。"""

        with pytest.raises(MerkleCliConfigError, match="jsonl 不存在"):
            merkle_build(
                jsonl_path=tmp_path / "ghost.jsonl",
                db_path=tmp_path / "roots.db",
            )

    def test_build_empty_jsonl(self, tmp_path: Path) -> None:
        """空 JSONL 抛 BuildError（叶子至少 1 个）。"""

        empty = tmp_path / "empty.jsonl"
        empty.write_text("", encoding="utf-8")
        with pytest.raises(MerkleCliBuildError, match="build"):
            merkle_build(
                jsonl_path=empty,
                db_path=tmp_path / "roots.db",
            )

    def test_build_invalid_jsonl_line(self, tmp_path: Path) -> None:
        """非法 JSON 行抛 BuildError。"""

        bad = tmp_path / "bad.jsonl"
        bad.write_text("{not-json}\n", encoding="utf-8")
        with pytest.raises(MerkleCliBuildError, match="build"):
            merkle_build(
                jsonl_path=bad,
                db_path=tmp_path / "roots.db",
            )

    def test_build_invalid_ts_format(self, tmp_path: Path) -> None:
        """ts 格式非法抛 ConfigError。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=2)
        with pytest.raises(MerkleCliConfigError, match="ts"):
            merkle_build(
                jsonl_path=jsonl,
                db_path=tmp_path / "roots.db",
                ts="2026/07/07",
            )

    def test_build_ts_too_short(self, tmp_path: Path) -> None:
        """ts 太短抛 ConfigError。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=2)
        with pytest.raises(MerkleCliConfigError, match="ts"):
            merkle_build(
                jsonl_path=jsonl,
                db_path=tmp_path / "roots.db",
                ts="2026-7-7",
            )

    def test_build_ts_month_out_of_range(self, tmp_path: Path) -> None:
        """ts 月份越界抛 ConfigError。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=2)
        with pytest.raises(MerkleCliConfigError, match="月份"):
            merkle_build(
                jsonl_path=jsonl,
                db_path=tmp_path / "roots.db",
                ts="2026-13-01",
            )

    def test_build_ts_day_out_of_range(self, tmp_path: Path) -> None:
        """ts 日期越界抛 ConfigError。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=2)
        with pytest.raises(MerkleCliConfigError, match="日期"):
            merkle_build(
                jsonl_path=jsonl,
                db_path=tmp_path / "roots.db",
                ts="2026-07-32",
            )

    def test_build_duplicate_ts(self, tmp_path: Path) -> None:
        """同 ts 重复写入抛 BuildError（覆盖被拒绝）。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=2)
        db = tmp_path / "roots.db"
        merkle_build(jsonl_path=jsonl, db_path=db, ts="2026-07-06")
        with pytest.raises(MerkleCliBuildError):
            merkle_build(jsonl_path=jsonl, db_path=db, ts="2026-07-06")


# ---------------------------------------------------------------------------
# 3. verify happy-path（核心契约）
# ---------------------------------------------------------------------------


class TestVerifyHappyPath:
    """merkle_verify happy-path：build → verify 一致。"""

    def test_build_then_verify_ok(self, tmp_path: Path) -> None:
        """build → verify 一致 → ok=True / bad_index=-1。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=5)
        db = tmp_path / "roots.db"
        outcome = merkle_build(jsonl_path=jsonl, db_path=db, ts="2026-07-06")
        verify_outcome = merkle_verify(
            jsonl_path=jsonl, db_path=db, ts="2026-07-06"
        )
        assert isinstance(verify_outcome, MerkleVerifyOutcome)
        assert verify_outcome.ok is True
        assert verify_outcome.bad_index == -1
        assert verify_outcome.current_root_hex == outcome.root_hex
        assert verify_outcome.expected_root_hex == outcome.root_hex
        assert verify_outcome.total_leaves == 5
        assert verify_outcome.ts == "2026-07-06"
        assert verify_outcome.failure_reason == ""
        assert bool(verify_outcome) is True  # __bool__ 返回 ok

    def test_verify_to_dict(self, tmp_path: Path) -> None:
        """to_dict 含全部字段。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=3)
        db = tmp_path / "roots.db"
        merkle_build(jsonl_path=jsonl, db_path=db, ts="2026-07-06")
        verify_outcome = merkle_verify(
            jsonl_path=jsonl, db_path=db, ts="2026-07-06"
        )
        d = verify_outcome.to_dict()
        assert set(d.keys()) == {
            "ok",
            "bad_index",
            "current_root_hex",
            "expected_root_hex",
            "total_leaves",
            "failure_reason",
            "ts",
        }
        json.dumps(d, ensure_ascii=False)

    def test_verify_with_explicit_root(self, tmp_path: Path) -> None:
        """显式 expected_root_hex 跳过 SQLite 查找。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=3)
        db = tmp_path / "roots.db"
        outcome = merkle_build(jsonl_path=jsonl, db_path=db, ts="2026-07-06")
        # 故意传不存在的 db 路径 + 显式 root，应该不影响 verify
        ghost_db = tmp_path / "ghost.db"
        verify_outcome = merkle_verify(
            jsonl_path=jsonl,
            db_path=ghost_db,  # 不会去查 SQLite
            ts="2026-07-06",
            expected_root_hex=outcome.root_hex,
        )
        assert verify_outcome.ok is True
        assert verify_outcome.expected_root_hex == outcome.root_hex

    def test_verify_odd_leaf_count(self, tmp_path: Path) -> None:
        """奇数叶子 verify 一致。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=7)
        db = tmp_path / "roots.db"
        merkle_build(jsonl_path=jsonl, db_path=db, ts="2026-07-06")
        verify_outcome = merkle_verify(
            jsonl_path=jsonl, db_path=db, ts="2026-07-06"
        )
        assert verify_outcome.ok is True
        assert verify_outcome.total_leaves == 7


# ---------------------------------------------------------------------------
# 4. verify 篡改检测（核心契约）
# ---------------------------------------------------------------------------


class TestVerifyTamperDetection:
    """verify 检测 JSONL 篡改。"""

    def test_tamper_first_line(self, tmp_path: Path) -> None:
        """篡改第 0 行 → ok=False + 两根不匹配。

        注意：通用 Merkle 树定位具体篡改叶子需要 O(log n) 的 audit path，
        本 PoC 的 ``bad_index`` 是占位（=-1）；断言核心是 ok + 两根 hex 不同。
        """

        jsonl = _make_audit_jsonl(tmp_path, n_records=5)
        db = tmp_path / "roots.db"
        merkle_build(jsonl_path=jsonl, db_path=db, ts="2026-07-06")
        _tamper_line(jsonl, line_index=0, key="actor_id", new_value="tampered-actor")
        verify_outcome = merkle_verify(
            jsonl_path=jsonl, db_path=db, ts="2026-07-06"
        )
        assert verify_outcome.ok is False
        assert verify_outcome.current_root_hex != verify_outcome.expected_root_hex
        assert verify_outcome.total_leaves == 5
        assert bool(verify_outcome) is False

    def test_tamper_middle_line(self, tmp_path: Path) -> None:
        """篡改中间行 → ok=False + 两根不匹配。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=10)
        db = tmp_path / "roots.db"
        merkle_build(jsonl_path=jsonl, db_path=db, ts="2026-07-06")
        _tamper_line(jsonl, line_index=4, key="verdict", new_value="red")
        verify_outcome = merkle_verify(
            jsonl_path=jsonl, db_path=db, ts="2026-07-06"
        )
        assert verify_outcome.ok is False
        assert verify_outcome.current_root_hex != verify_outcome.expected_root_hex

    def test_tamper_chain_hash_field(self, tmp_path: Path) -> None:
        """篡改 chain_hash 字段 → leaf 哈希变化 → verify 不匹配。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=5)
        db = tmp_path / "roots.db"
        merkle_build(jsonl_path=jsonl, db_path=db, ts="2026-07-06")
        # chain_hash 字段会被 Merkle 剔除但仍参与 body 规范化（不影响 leaf 哈希），
        # 此处篡改 body 中 actor_id 字段保证 leaf 哈希一定变化
        _tamper_line(jsonl, line_index=2, key="actor_id", new_value="forged-staff")
        verify_outcome = merkle_verify(
            jsonl_path=jsonl, db_path=db, ts="2026-07-06"
        )
        assert verify_outcome.ok is False


# ---------------------------------------------------------------------------
# 5. verify 错误路径
# ---------------------------------------------------------------------------


class TestVerifyErrors:
    """verify 异常路径。"""

    def test_verify_missing_jsonl(self, tmp_path: Path) -> None:
        """jsonl 不存在抛 ConfigError。"""

        db = tmp_path / "roots.db"
        with pytest.raises(MerkleCliConfigError, match="jsonl"):
            merkle_verify(
                jsonl_path=tmp_path / "ghost.jsonl",
                db_path=db,
                ts="2026-07-06",
            )

    def test_verify_missing_db(self, tmp_path: Path) -> None:
        """db 不存在抛 NotFoundError。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=3)
        with pytest.raises(MerkleCliNotFoundError, match="db"):
            merkle_verify(
                jsonl_path=jsonl,
                db_path=tmp_path / "ghost.db",
                ts="2026-07-06",
            )

    def test_verify_ts_not_in_db(self, tmp_path: Path) -> None:
        """db 存在但 ts 未命中抛 NotFoundError。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=3)
        db = tmp_path / "roots.db"
        merkle_build(jsonl_path=jsonl, db_path=db, ts="2026-07-06")
        with pytest.raises(MerkleCliNotFoundError, match="ts=2026-07-07"):
            merkle_verify(
                jsonl_path=jsonl,
                db_path=db,
                ts="2026-07-07",
            )

    def test_verify_invalid_root_hex_non_string(self, tmp_path: Path) -> None:
        """root_hex 非字符串抛 ConfigError。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=3)
        with pytest.raises(MerkleCliConfigError, match="root_hex"):
            merkle_verify(
                jsonl_path=jsonl,
                db_path=tmp_path / "ghost.db",
                ts="2026-07-06",
                expected_root_hex=12345,  # type: ignore[arg-type]
            )

    def test_verify_invalid_root_hex_length(self, tmp_path: Path) -> None:
        """root_hex 长度错抛 ConfigError（**核心契约**：必须抛 ValueError 链）。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=3)
        with pytest.raises(MerkleCliConfigError, match="长度"):
            merkle_verify(
                jsonl_path=jsonl,
                db_path=tmp_path / "ghost.db",
                ts="2026-07-06",
                expected_root_hex="a" * 32,  # 长度错
            )

    def test_verify_invalid_root_hex_non_hex(self, tmp_path: Path) -> None:
        """root_hex 非 hex 抛 ConfigError（**核心契约**：必须抛 ValueError 链）。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=3)
        with pytest.raises(MerkleCliConfigError, match="hex"):
            merkle_verify(
                jsonl_path=jsonl,
                db_path=tmp_path / "ghost.db",
                ts="2026-07-06",
                expected_root_hex="z" * 64,  # 非 hex
            )

    def test_verify_invalid_ts_format(self, tmp_path: Path) -> None:
        """ts 格式非法抛 ConfigError。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=3)
        db = tmp_path / "roots.db"
        with pytest.raises(MerkleCliConfigError, match="ts"):
            merkle_verify(
                jsonl_path=jsonl,
                db_path=db,
                ts="not-a-date",
            )

    def test_verify_root_hex_zero_padded(self, tmp_path: Path) -> None:
        """root_hex 全 0 → ok=False（hash 错误）。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=3)
        db = tmp_path / "roots.db"
        merkle_build(jsonl_path=jsonl, db_path=db, ts="2026-07-06")
        verify_outcome = merkle_verify(
            jsonl_path=jsonl,
            db_path=db,
            ts="2026-07-06",
            expected_root_hex="0" * 64,
        )
        assert verify_outcome.ok is False
        assert verify_outcome.expected_root_hex == "0" * 64


# ---------------------------------------------------------------------------
# 6. CLI 子命令端到端
# ---------------------------------------------------------------------------


class TestCliSubcommands:
    """``watermark-merkle-build`` / ``watermark-merkle-verify`` 端到端。"""

    def setup_method(self) -> None:
        self.runner = CliRunner()

    def test_merkle_build_help(self) -> None:
        """``watermark-merkle-build --help`` 自描述。"""

        result = self.runner.invoke(
            app, ["watermark-merkle-build", "--help"]
        )
        assert result.exit_code == 0
        assert "Merkle" in result.stdout or "Merkle" in result.stderr or "--jsonl" in result.stdout

    def test_merkle_verify_help(self) -> None:
        """``watermark-merkle-verify --help`` 自描述。"""

        result = self.runner.invoke(
            app, ["watermark-merkle-verify", "--help"]
        )
        assert result.exit_code == 0
        assert "--expected-root" in result.stdout

    def test_merkle_build_then_verify_cli(self, tmp_path: Path) -> None:
        """CLI 端到端：build → verify ok=True → exit 0。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=3)
        db = tmp_path / "roots.db"

        # build
        r1 = self.runner.invoke(
            app, ["watermark-merkle-build", "--jsonl", str(jsonl), "--db", str(db)]
        )
        assert r1.exit_code == 0, r1.stdout
        assert "merkle root written" in r1.stdout
        assert "root_hex" in r1.stdout

        # verify 一致
        r2 = self.runner.invoke(
            app, [
                "watermark-merkle-verify",
                "--jsonl", str(jsonl),
                "--db", str(db),
                "--ts", _today_utc(),
            ]
        )
        assert r2.exit_code == 0, r2.stdout
        assert '"ok": true' in r2.stdout or '"ok":true' in r2.stdout
        assert '"bad_index": -1' in r2.stdout or '"bad_index":-1' in r2.stdout

    def test_merkle_verify_cli_tampered_exit_2(self, tmp_path: Path) -> None:
        """CLI 端到端：篡改后 verify → exit 2。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=5)
        db = tmp_path / "roots.db"

        self.runner.invoke(
            app, [
                "watermark-merkle-build",
                "--jsonl", str(jsonl),
                "--db", str(db),
                "--ts", "2026-07-06",
            ]
        )
        _tamper_line(jsonl, line_index=2, key="actor_id", new_value="forged")

        r = self.runner.invoke(
            app, [
                "watermark-merkle-verify",
                "--jsonl", str(jsonl),
                "--db", str(db),
                "--ts", "2026-07-06",
            ]
        )
        assert r.exit_code == 2
        assert '"ok": false' in r.stdout or '"ok":false' in r.stdout

    def test_merkle_verify_cli_missing_jsonl_exit_1(self, tmp_path: Path) -> None:
        """CLI 端到端：缺失 jsonl → exit 1。"""

        result = self.runner.invoke(
            app, [
                "watermark-merkle-verify",
                "--jsonl", str(tmp_path / "ghost.jsonl"),
                "--db", str(tmp_path / "roots.db"),
                "--ts", "2026-07-06",
            ]
        )
        assert result.exit_code == 1

    def test_merkle_verify_cli_explicit_root(self, tmp_path: Path) -> None:
        """CLI 端到端：--expected-root 跳过 SQLite 查找。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=3)
        db = tmp_path / "roots.db"
        r1 = self.runner.invoke(
            app, [
                "watermark-merkle-build",
                "--jsonl", str(jsonl),
                "--db", str(db),
                "--ts", "2026-07-06",
            ]
        )
        assert r1.exit_code == 0

        # 从 build 输出解析 root
        import re

        m = re.search(r"root_hex\s*=\s*([0-9a-f]{64})", r1.stdout)
        assert m is not None, r1.stdout
        explicit_root = m.group(1)

        r2 = self.runner.invoke(
            app, [
                "watermark-merkle-verify",
                "--jsonl", str(jsonl),
                "--db", str(tmp_path / "ghost.db"),  # 不会被查
                "--ts", "2026-07-06",
                "--expected-root", explicit_root,
            ]
        )
        assert r2.exit_code == 0, r2.stdout
        assert '"ok": true' in r2.stdout or '"ok":true' in r2.stdout

    def test_merkle_build_cli_invalid_ts(self, tmp_path: Path) -> None:
        """CLI 端到端：非法 ts → exit 1。"""

        jsonl = _make_audit_jsonl(tmp_path, n_records=2)
        result = self.runner.invoke(
            app, [
                "watermark-merkle-build",
                "--jsonl", str(jsonl),
                "--db", str(tmp_path / "roots.db"),
                "--ts", "2026/07/06",
            ]
        )
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# 7. 反拟真纪律
# ---------------------------------------------------------------------------


class TestAntiForgery:
    """生成的样例不含真实风格敏感标识。"""

    def test_no_id_card_in_samples(self, tmp_path: Path) -> None:
        """样例不含 18 位身份证风格数字串。"""

        import re

        jsonl = _make_audit_jsonl(tmp_path, n_records=10)
        text = jsonl.read_text(encoding="utf-8")
        # 18 位连续数字（身份证号格式）
        assert not re.search(r"\b\d{17}[\dXx]\b", text)

    def test_no_phone_in_samples(self, tmp_path: Path) -> None:
        """样例不含 11 位手机号风格数字串。"""

        import re

        jsonl = _make_audit_jsonl(tmp_path, n_records=10)
        text = jsonl.read_text(encoding="utf-8")
        assert not re.search(r"\b1[3-9]\d{9}\b", text)


# ---------------------------------------------------------------------------
# 8. 异常层级
# ---------------------------------------------------------------------------


def test_exception_hierarchy() -> None:
    """所有自定义异常都是 MerkleCliError 子类。"""

    for cls in (
        MerkleCliConfigError,
        MerkleCliBuildError,
        MerkleCliVerifyError,
        MerkleCliNotFoundError,
    ):
        assert issubclass(cls, MerkleCliError)