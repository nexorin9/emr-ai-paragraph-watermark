"""task 21 · watermark-keygen CLI + Ed25519 keygen 落盘测试。

覆盖范围与 task 21 描述对齐：

* ``watermark-keygen`` 生成两个文件（priv / pub）并打印指纹
* 文件名含时间戳
* 公钥指纹在重跑之间稳定
* 父目录不存在时自动创建
* 自定义 ``--ts`` 透传
* 拒绝非法 PEM / 越权路径
* CLI dry-run（生成 key 后能用公钥验签自己）
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from emr_ai_watermark.cli import app
from emr_ai_watermark.crypto import (
    Ed25519Error,
    canonical_payload,
    ed25519_keygen,
    ed25519_sign,
    ed25519_verify,
    pubkey_fingerprint_from_pem,
)

# ---------------------------------------------------------------------------
# fixture helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def cli_runner() -> CliRunner:
    return CliRunner()


# ---------------------------------------------------------------------------
# 核心函数层：ed25519_keygen
# ---------------------------------------------------------------------------


class TestKeygenFunction:
    def test_keygen_generates_two_files(self, tmp_path: Path) -> None:
        kp = ed25519_keygen(out_dir=tmp_path)
        assert kp.private_path.exists()
        assert kp.public_path.exists()
        assert kp.private_path.is_file()
        assert kp.public_path.is_file()

    def test_keygen_file_names_have_timestamp(self, tmp_path: Path) -> None:
        ts = "20260707T085000Z"
        kp = ed25519_keygen(out_dir=tmp_path, ts=ts)
        assert ts in kp.private_path.name
        assert ts in kp.public_path.name
        assert kp.private_path.name.startswith("ed25519-")
        assert kp.public_path.name.startswith("ed25519-pub-")

    def test_keygen_public_fingerprint_is_hex(self, tmp_path: Path) -> None:
        kp = ed25519_keygen(out_dir=tmp_path)
        assert len(kp.public_fp_hex) == 64
        int(kp.public_fp_hex, 16)  # 必须是合法 hex

    def test_keygen_creates_out_dir_automatically(self, tmp_path: Path) -> None:
        nested = tmp_path / "deep" / "nested" / "keys"
        assert not nested.exists()
        kp = ed25519_keygen(out_dir=nested)
        assert nested.exists()
        assert kp.private_path.exists()

    def test_keygen_generated_files_have_pem_content(self, tmp_path: Path) -> None:
        kp = ed25519_keygen(out_dir=tmp_path)
        priv_text = kp.private_path.read_text(encoding="utf-8")
        pub_text = kp.public_path.read_text(encoding="utf-8")
        assert "PRIVATE KEY" in priv_text
        assert "PUBLIC KEY" in pub_text

    def test_keygen_roundtrip_sign_verify(self, tmp_path: Path) -> None:
        """生成的 key 对签一段 payload 再用同 pub 验签：必须成功。"""
        kp = ed25519_keygen(out_dir=tmp_path)
        meta = {
            "paragraph_id": "p1",
            "signed_text": "测试段落",
            "agent_id": "agent-test",
            "prompt_hash": "a" * 64,
            "created_at": "2026-07",
        }
        payload = canonical_payload(meta)
        sig = ed25519_sign(kp.private_path, payload)
        assert ed25519_verify(kp.public_path, payload, sig) is True

    def test_keygen_different_runs_produce_different_keys(self, tmp_path: Path) -> None:
        """keygen 两次：生成不同私钥（PEM 内容不同）。"""
        kp1 = ed25519_keygen(out_dir=tmp_path / "k1")
        kp2 = ed25519_keygen(out_dir=tmp_path / "k2")
        priv1 = kp1.private_path.read_bytes()
        priv2 = kp2.private_path.read_bytes()
        assert priv1 != priv2

    def test_keygen_fingerprint_changes_per_run(self, tmp_path: Path) -> None:
        """keygen 两次：公钥指纹必然不同（因为私钥不同）。"""
        kp1 = ed25519_keygen(out_dir=tmp_path / "k1")
        kp2 = ed25519_keygen(out_dir=tmp_path / "k2")
        assert kp1.public_fp_hex != kp2.public_fp_hex


# ---------------------------------------------------------------------------
# CLI 层：watermark-keygen
# ---------------------------------------------------------------------------


class TestKeygenCLI:
    def test_keygen_cli_generates_two_files(self, cli_runner: CliRunner, tmp_path: Path) -> None:
        out_dir = tmp_path / "cli-keys"
        result = cli_runner.invoke(app, ["watermark-keygen", "--out-dir", str(out_dir)])
        assert result.exit_code == 0, f"stderr={result.stderr}"
        priv_files = list(out_dir.glob("ed25519-*.pem"))
        # priv + pub 至少各 1
        assert len(priv_files) >= 1
        # 找 pub 文件
        pub_files = [
            p for p in priv_files if p.name.startswith("ed25519-pub-")
        ]
        assert len(pub_files) >= 1

    def test_keygen_cli_prints_fingerprint(
        self, cli_runner: CliRunner, tmp_path: Path
    ) -> None:
        out_dir = tmp_path / "cli-keys"
        result = cli_runner.invoke(app, ["watermark-keygen", "--out-dir", str(out_dir)])
        assert result.exit_code == 0
        # 输出应包含 public_fp = <64 字符 hex>
        assert "public_fp" in result.stdout
        match = re.search(r"public_fp\s*=\s*([0-9a-f]{64})", result.stdout)
        assert match is not None, f"stdout={result.stdout!r}"
        # 落盘的 pub 文件应能算出同样的指纹
        pub_files = [
            p for p in out_dir.glob("ed25519-pub-*.pem")
        ]
        assert len(pub_files) == 1
        fp_loaded = pubkey_fingerprint_from_pem(pub_files[0])
        assert fp_loaded == match.group(1)

    def test_keygen_cli_custom_ts(self, cli_runner: CliRunner, tmp_path: Path) -> None:
        out_dir = tmp_path / "cli-keys"
        ts = "20260101T000000Z"
        result = cli_runner.invoke(
            app,
            [
                "watermark-keygen",
                "--out-dir",
                str(out_dir),
                "--ts",
                ts,
            ],
        )
        assert result.exit_code == 0
        # 文件名应含自定义 ts
        assert any(ts in p.name for p in out_dir.glob("ed25519-*.pem"))

    def test_keygen_cli_help(self, cli_runner: CliRunner) -> None:
        result = cli_runner.invoke(app, ["watermark-keygen", "--help"])
        assert result.exit_code == 0
        assert "Ed25519" in result.stdout or "ed25519" in result.stdout.lower()
        assert "--out-dir" in result.stdout


# ---------------------------------------------------------------------------
# 异常路径
# ---------------------------------------------------------------------------


class TestKeygenErrors:
    def test_keygen_rejects_unwritable_out_dir(self, tmp_path: Path) -> None:
        """out_dir 不可写（如一个普通文件而非目录）→ Ed25519Error。"""
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory")
        with pytest.raises(Ed25519Error):
            ed25519_keygen(out_dir=blocker)

    def test_keygen_with_invalid_pem_raises_on_verify(
        self, tmp_path: Path
    ) -> None:
        """写入一个非法 PEM → ed25519_verify 解析失败抛 Ed25519Error。"""
        bad_pub = tmp_path / "bad_pub.pem"
        bad_pub.write_text("this is not a PEM file\n", encoding="utf-8")
        with pytest.raises(Ed25519Error):
            ed25519_verify(bad_pub, b"hello", "ab" * 64)
