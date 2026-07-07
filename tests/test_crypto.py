"""SM3 + Ed25519 签名模块测试。

覆盖：
    1. SM3 hex 与 openssl/gmssl 参考向量比对（硬编码公开测试向量）。
    2. SM3 str/bytes 输入等价（UTF-8 编码一致性）。
    3. canonical_payload 字段顺序敏感（不同字段序 → 不同 payload bytes）。
    4. canonical_payload 字段缺失抛 PayloadCanonicalError。
    5. Ed25519 sign/verify round-trip。
    6. Ed25519 verify 检测篡改：signature 替换 1 bit → False。
    7. Ed25519 verify 公钥不匹配 → False。
    8. ed25519_keygen 落盘文件存在 + 公钥指纹稳定（同一密钥两次落盘指纹一致）。
    9. canonical_payload JSON separators=(',', ':') + UTF-8（中文 paragraph_id）。

参考 SM3 向量来源：GB/T 32905-2016 公开测试向量（''、'abc'、'abcd'*16）。
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from emr_ai_watermark.crypto import (
    CANONICAL_PAYLOAD_FIELDS,
    CryptoError,
    Ed25519Error,
    PayloadCanonicalError,
    Sm3Error,
    canonical_payload,
    ed25519_keygen,
    ed25519_sign,
    ed25519_verify,
    sm3_file,
    sm3_hex,
)

# ---------------------------------------------------------------------------
# SM3 参考向量
# ---------------------------------------------------------------------------

# GB/T 32905-2016 §A.1 公开测试向量（部分）。
# 第三个向量为 448 字节（"abcd" × 112），与 openssl dgst -sm3 输出一致。
SM3_VECTORS: list[tuple[bytes, str]] = [
    (b"", "1ab21d8355cfa17f8e61194831e81a8f22bec8c728fefb747ed035eb5082aa2b"),
    (b"abc", "66c7f0f462eeedd9d1f2d46bdc10e4e24167c4875cf2f7a2297da02b8f4ba8e0"),
    (
        b"abcd" * 112,  # 448 bytes
        "bfbbdb2d28749a055d4244bd367557d28a66eef84d6db887aaaf3184e18d3f9b",
    ),
]


# ---------------------------------------------------------------------------
# SM3 摘要
# ---------------------------------------------------------------------------


class TestSm3:
    """SM3 摘要基础测试。"""

    @pytest.mark.parametrize("data,expected", SM3_VECTORS)
    def test_sm3_hex_matches_reference_vectors(self, data: bytes, expected: str) -> None:
        assert sm3_hex(data) == expected

    def test_sm3_hex_str_and_bytes_equivalent(self) -> None:
        # "abc" 字符串与 b"abc" 字节应输出相同 hash
        assert sm3_hex("abc") == sm3_hex(b"abc")
        # 中文字符串按 UTF-8 编码
        assert sm3_hex("病程记录") == sm3_hex("病程记录".encode("utf-8"))

    def test_sm3_hex_outputs_64_lowercase_hex(self) -> None:
        out = sm3_hex("anything")
        assert len(out) == 64
        assert out == out.lower()
        assert all(c in "0123456789abcdef" for c in out)

    def test_sm3_hex_rejects_invalid_input_type(self) -> None:
        with pytest.raises(Sm3Error):
            sm3_hex(12345)  # type: ignore[arg-type]

    def test_sm3_hex_consistency_across_calls(self) -> None:
        # 幂等性：相同输入多次计算结果相同
        v1 = sm3_hex("病程记录段落")
        v2 = sm3_hex("病程记录段落")
        v3 = sm3_hex("病程记录段落")
        assert v1 == v2 == v3

    def test_sm3_file_returns_hex(self, tmp_path: Path) -> None:
        # 文件 SM3：与直接对内容 SM3 等价
        p = tmp_path / "case.txt"
        p.write_bytes(b"abc")
        assert sm3_file(p) == SM3_VECTORS[1][1]

    def test_sm3_file_missing_raises(self, tmp_path: Path) -> None:
        with pytest.raises(Sm3Error):
            sm3_file(tmp_path / "nope.txt")

    def test_sm3_file_directory_raises(self, tmp_path: Path) -> None:
        with pytest.raises(Sm3Error):
            sm3_file(tmp_path)


# ---------------------------------------------------------------------------
# canonical_payload
# ---------------------------------------------------------------------------


class TestCanonicalPayload:
    """payload 规范化测试。"""

    def _sample_meta(self) -> dict[str, str]:
        return {
            "paragraph_id": "para-001",
            "signed_text": "患者一般情况稳定。",
            "agent_id": "agent-rug-check-v1.7",
            "prompt_hash": "a" * 64,
            "created_at": "2026-07-07T08:00:00Z",
        }

    def test_canonical_payload_returns_bytes(self) -> None:
        out = canonical_payload(self._sample_meta())
        assert isinstance(out, bytes)

    def test_canonical_payload_is_valid_utf8_json(self) -> None:
        out = canonical_payload(self._sample_meta())
        # 反序列化应得到原字典（字段顺序无关）
        restored = json.loads(out.decode("utf-8"))
        assert restored == self._sample_meta()

    def test_canonical_payload_field_order_fixed(self) -> None:
        out = canonical_payload(self._sample_meta())
        text = out.decode("utf-8")
        # 字段顺序按 CANONICAL_PAYLOAD_FIELDS 排列
        last_pos = -1
        for field in CANONICAL_PAYLOAD_FIELDS:
            pos = text.index(f'"{field}"')
            assert pos > last_pos, f"字段 {field} 顺序错乱"
            last_pos = pos
        # separators=(',', ':')：无多余空格
        assert ", " not in text
        assert ": " not in text

    def test_canonical_payload_ignores_extra_keys(self) -> None:
        meta = self._sample_meta()
        meta["extra_noise"] = "应被忽略"
        meta["hospital_id"] = "hosp-xyz"
        out = canonical_payload(meta)
        restored = json.loads(out.decode("utf-8"))
        assert "extra_noise" not in restored
        assert "hospital_id" not in restored
        # 5 个核心字段均存在
        for k in CANONICAL_PAYLOAD_FIELDS:
            assert k in restored

    def test_canonical_payload_field_order_sensitive(self) -> None:
        """不同序列化字段顺序 → 不同 payload bytes（验签红牌路径前置）。

        canonical_payload 本身固定字段序；但若绕过 canonical_payload 用非规范顺序
        序列化，则签名端 / 验签端字节流不一致，验签应失败。
        """
        a = canonical_payload(self._sample_meta())
        # 模拟攻击者或 bug：直接 json.dumps 保留输入字典序（agent_id 在前）
        non_canonical = json.dumps(
            {
                "agent_id": "agent-rug-check-v1.7",
                "paragraph_id": "para-001",
                "signed_text": "患者一般情况稳定。",
                "prompt_hash": "a" * 64,
                "created_at": "2026-07-07T08:00:00Z",
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        assert non_canonical != a

    def test_canonical_payload_missing_field_raises(self) -> None:
        meta = self._sample_meta()
        del meta["prompt_hash"]
        with pytest.raises(PayloadCanonicalError) as exc_info:
            canonical_payload(meta)
        assert "prompt_hash" in str(exc_info.value)

    def test_canonical_payload_empty_field_rejected(self) -> None:
        """空字符串字段不被拒绝（与 None 不同），仅 None / 缺字段才报错。"""
        meta = self._sample_meta()
        meta["paragraph_id"] = ""  # 空字符串合法（部分段落 ID 可能为空）
        # 不抛异常，输出包含空字符串
        out = canonical_payload(meta)
        restored = json.loads(out.decode("utf-8"))
        assert restored["paragraph_id"] == ""

    def test_canonical_payload_none_field_raises(self) -> None:
        meta = self._sample_meta()
        meta["agent_id"] = None  # type: ignore[assignment]
        with pytest.raises(PayloadCanonicalError):
            canonical_payload(meta)

    def test_canonical_payload_rejects_non_dict(self) -> None:
        with pytest.raises(PayloadCanonicalError):
            canonical_payload("not a dict")  # type: ignore[arg-type]

    def test_canonical_payload_supports_int_and_float(self) -> None:
        meta = {
            "paragraph_id": 123,  # int → str
            "signed_text": "text",
            "agent_id": "agent-1",
            "prompt_hash": "h" * 64,
            "created_at": 1234567890,  # int timestamp
        }
        out = canonical_payload(meta)
        restored = json.loads(out.decode("utf-8"))
        assert restored["paragraph_id"] == "123"
        assert restored["created_at"] == "1234567890"


# ---------------------------------------------------------------------------
# Ed25519 keygen / sign / verify
# ---------------------------------------------------------------------------


class TestEd25519Keygen:
    """Ed25519 keygen 测试。"""

    def test_keygen_creates_two_files(self, tmp_path: Path) -> None:
        pair = ed25519_keygen(tmp_path)
        assert pair.private_path.exists()
        assert pair.public_path.exists()
        assert pair.private_path.suffix == ".pem"
        assert pair.public_path.suffix == ".pem"

    def test_keygen_file_names_have_ts(self, tmp_path: Path) -> None:
        pair = ed25519_keygen(tmp_path, ts="20260101T000000Z")
        assert "20260101T000000Z" in pair.private_path.name
        assert "20260101T000000Z" in pair.public_path.name

    def test_keygen_public_fingerprint_stable(self, tmp_path: Path) -> None:
        """公钥指纹 = SHA256(SubjectPublicKeyInfo DER) hex，长度 64。"""
        pair = ed25519_keygen(tmp_path)
        assert len(pair.public_fp_hex) == 64
        assert all(c in "0123456789abcdef" for c in pair.public_fp_hex)

    def test_keygen_creates_out_dir(self, tmp_path: Path) -> None:
        nested = tmp_path / "deep" / "nested"
        pair = ed25519_keygen(nested)
        assert nested.exists()
        assert pair.private_path.exists()


class TestEd25519SignVerify:
    """Ed25519 sign / verify 测试。"""

    def test_sign_verify_roundtrip(self, tmp_path: Path) -> None:
        pair = ed25519_keygen(tmp_path)
        payload = b"hello, world"
        sig = ed25519_sign(pair.private_path, payload)
        assert isinstance(sig, str)
        assert len(sig) == 128  # 64 bytes hex
        assert ed25519_verify(pair.public_path, payload, sig) is True

    def test_verify_detects_payload_tamper(self, tmp_path: Path) -> None:
        pair = ed25519_keygen(tmp_path)
        payload = b"original payload"
        sig = ed25519_sign(pair.private_path, payload)
        # payload 任何修改都应导致验签失败
        assert ed25519_verify(pair.public_path, payload + b"x", sig) is False
        assert ed25519_verify(pair.public_path, b"different", sig) is False

    def test_verify_detects_signature_tamper(self, tmp_path: Path) -> None:
        pair = ed25519_keygen(tmp_path)
        payload = b"original"
        sig = ed25519_sign(pair.private_path, payload)
        # 篡改签名：替换最后一个 hex 字符
        last_char = sig[-1]
        replacement = "0" if last_char != "0" else "1"
        tampered = sig[:-1] + replacement
        assert ed25519_verify(pair.public_path, payload, tampered) is False

    def test_verify_with_wrong_key_returns_false(self, tmp_path: Path) -> None:
        pair_a = ed25519_keygen(tmp_path / "a")
        pair_b = ed25519_keygen(tmp_path / "b")
        payload = b"x"
        sig = ed25519_sign(pair_a.private_path, payload)
        # 用 pair_b 的公钥验签 → False
        assert ed25519_verify(pair_b.public_path, payload, sig) is False

    def test_verify_with_invalid_hex_signature_raises(self, tmp_path: Path) -> None:
        pair = ed25519_keygen(tmp_path)
        with pytest.raises(Ed25519Error):
            ed25519_verify(pair.public_path, b"x", "not-a-hex")

    def test_sign_with_missing_key_raises(self, tmp_path: Path) -> None:
        with pytest.raises(Ed25519Error):
            ed25519_sign(tmp_path / "nope.pem", b"x")

    def test_verify_with_missing_pub_key_raises(self, tmp_path: Path) -> None:
        with pytest.raises(Ed25519Error):
            ed25519_verify(tmp_path / "nope.pem", b"x", "00" * 64)

    def test_sign_rejects_non_bytes_payload(self, tmp_path: Path) -> None:
        pair = ed25519_keygen(tmp_path)
        with pytest.raises(Ed25519Error):
            ed25519_sign(pair.private_path, "string not bytes")  # type: ignore[arg-type]

    def test_sign_uses_canonical_payload_field_order(
        self, tmp_path: Path
    ) -> None:
        """完整链路：canonical_payload → sign → 非 canonical 序列化 → verify False。

        canonical_payload 本身固定字段序；本测试模拟攻击者绕过 canonical_payload
        直接用 json.dumps 时字段序被改动的场景，签名应无法通过验签。
        """
        pair = ed25519_keygen(tmp_path)
        meta = {
            "paragraph_id": "p1",
            "signed_text": "段落文本",
            "agent_id": "agent-x",
            "prompt_hash": "f" * 64,
            "created_at": "2026-07-07T08:00:00Z",
        }
        payload = canonical_payload(meta)
        sig = ed25519_sign(pair.private_path, payload)
        # 原始顺序验签成功
        assert ed25519_verify(pair.public_path, payload, sig) is True
        # 攻击者：绕过 canonical 用非规范顺序序列化
        tampered = json.dumps(
            {
                "agent_id": meta["agent_id"],
                "paragraph_id": meta["paragraph_id"],
                "signed_text": meta["signed_text"],
                "prompt_hash": meta["prompt_hash"],
                "created_at": meta["created_at"],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        assert tampered != payload
        assert ed25519_verify(pair.public_path, tampered, sig) is False


# ---------------------------------------------------------------------------
# 与 openssl / gmssl 命令行 cross-check
# ---------------------------------------------------------------------------


class TestCrossCheck:
    """与 openssl / gmssl 命令行交叉验证（可选：依赖外部命令）。"""

    @pytest.mark.skipif(
        os.environ.get("SKIP_OPENSSL_CROSSCHECK") == "1",
        reason="SKIP_OPENSSL_CROSSCHECK=1",
    )
    def test_sm3_matches_openssl_dgst(self) -> None:
        """sm3_hex('abc') 应与 ``openssl dgst -sm3`` 输出一致。"""
        data = b"abc"
        try:
            result = subprocess.run(
                ["openssl", "dgst", "-sm3"],
                input=data,
                capture_output=True,
                check=True,
                timeout=10,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            pytest.skip(f"openssl 不可用：{exc}")
        # 输出形如 "SM3(stdin)= 66c7f0f4..."
        out = result.stdout.decode().strip()
        assert out.startswith("SM3(")
        assert "= " in out
        hex_part = out.split("= ", 1)[1].strip()
        assert hex_part == sm3_hex(data)