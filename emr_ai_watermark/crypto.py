"""SM3 摘要 + Ed25519 签名 / 验签 模块。

设计要点
========

* **SM3 (国密)** — 通过 ``gmssl.sm3`` 计算原文 / 文件 / payload 的 SM3 摘要，
  输出 64 字符 hex 字符串。PoC 阶段通过参考向量（openssl dgst -sm3）做交叉验证。
* **Ed25519** — 通过 ``cryptography.hazmat.primitives.asymmetric.ed25519``
  生成私钥 / 公钥对、对字节串做签名 / 验签；私钥以 PEM 格式落盘（PKCS8）。
* **payload 规范化** — 验签要求被签名字节串在签名端与验签端**完全一致**；
  本模块定义 ``canonical_payload(meta)`` 函数，按固定字段序
  (paragraph_id / signed_text / agent_id / prompt_hash / created_at) JSON 序列化，
  保证跨端一致。
* **keygen** — 提供 ``ed25519_keygen(out_dir)`` 落 priv/pub 两份 PEM 文件
  并返回指纹 (hex SHA256 of pub DER)。

命名风格遵循项目其它模块（zwc.py / embed.py）：类型注解、文档字符串中文，
异常类继承自统一基类。
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from gmssl import sm3 as _gmssl_sm3
from gmssl import func as _gmssl_func

# ---------------------------------------------------------------------------
# 异常类
# ---------------------------------------------------------------------------


class CryptoError(Exception):
    """crypto 模块通用异常基类。"""


class Sm3Error(CryptoError):
    """SM3 摘要计算失败（输入异常 / 长度异常）。"""


class Ed25519Error(CryptoError):
    """Ed25519 签名 / 验签 / keygen 失败。"""


class PayloadCanonicalError(CryptoError):
    """payload 规范化失败（字段缺失 / 类型异常）。"""


# ---------------------------------------------------------------------------
# 公共常量
# ---------------------------------------------------------------------------

# payload 规范化字段顺序：与 spec.md §4.2 段落元数据契约对齐
CANONICAL_PAYLOAD_FIELDS: tuple[str, ...] = (
    "paragraph_id",
    "signed_text",
    "agent_id",
    "prompt_hash",
    "created_at",
)

# 私钥 PEM 默认编码（PKCS8）
_DEFAULT_PEM_PRIVATE_TAG = serialization.PrivateFormat.PKCS8
_DEFAULT_PEM_ENCRYPTION = serialization.NoEncryption()
# 公钥 PEM 默认编码（SubjectPublicKeyInfo）
_DEFAULT_PEM_PUBLIC_TAG = serialization.PublicFormat.SubjectPublicKeyInfo

# 私钥文件名前缀
_PRIV_PREFIX = "ed25519-"
_PUB_PREFIX = "ed25519-pub-"


# ---------------------------------------------------------------------------
# SM3 摘要
# ---------------------------------------------------------------------------


def _sm3_hex(data: bytes) -> str:
    """对原始字节串计算 SM3 摘要，返回 hex 字符串。

    Args:
        data: 输入字节串（任意长度）。

    Returns:
        64 字符小写 hex SM3 摘要。
    """
    if not isinstance(data, (bytes, bytearray)):
        raise Sm3Error(f"SM3 输入必须为 bytes，实际 {type(data).__name__}")
    data = bytes(data)
    # gmssl.sm3.sm3_hash 接受 list[int] 并返回 hex 字符串（内部会 mutate 列表）
    # 注意：传入 list 副本以避免污染调用方数据
    msg_list = list(_gmssl_func.bytes_to_list(data))
    return _gmssl_sm3.sm3_hash(msg_list)


def sm3_hex(data: Union[bytes, str]) -> str:
    """对 ``bytes`` 或 ``str`` 计算 SM3 摘要，返回 64 字符 hex 字符串。

    字符串按 UTF-8 编码。

    Args:
        data: 输入字节串或字符串。

    Returns:
        64 字符小写 hex SM3 摘要。
    """
    if isinstance(data, str):
        data = data.encode("utf-8")
    return _sm3_hex(data)


def sm3_file(path: Union[str, Path], chunk_bytes: int = 65536) -> str:
    """对文件做 SM3 摘要（流式分块），返回 64 字符 hex 字符串。

    Args:
        path: 文件路径。
        chunk_bytes: 每块读取字节数，默认 64 KiB。

    Returns:
        64 字符小写 hex SM3 摘要。

    Raises:
        Sm3Error: 文件不存在或不可读。
    """
    p = Path(path)
    if not p.exists():
        raise Sm3Error(f"文件不存在：{p}")
    if not p.is_file():
        raise Sm3Error(f"不是文件：{p}")
    # gmssl 不支持增量 SM3；此处用标准 hashlib 做 SHA256 作为兜底，
    # 但 SM3 必须一次性喂给底层接口。所以对文件 SM3：先全文读取再 sm3_bytes。
    # 仅对 PoC 体量（≤ 数 MB）适用；大文件应改用增量库（如 gmssl 的 sm3 流式扩展）。
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise Sm3Error(f"读取文件失败：{p}：{exc}") from exc
    return _sm3_hex(raw)


def sm3_file_sha256_fallback(path: Union[str, Path], chunk_bytes: int = 65536) -> str:
    """大文件 SM3 兜底：SHA256 + 文件大小标记；仅供日志记录用，**不应**作为签名摘要。"""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise Sm3Error(f"文件不存在或不是文件：{p}")
    h = hashlib.sha256()
    size = 0
    with open(p, "rb") as fh:
        while True:
            block = fh.read(chunk_bytes)
            if not block:
                break
            h.update(block)
            size += len(block)
    return f"sha256:{size}:{h.hexdigest()}"


# ---------------------------------------------------------------------------
# payload 规范化
# ---------------------------------------------------------------------------


def _coerce_str(value: Any, field: str) -> str:
    """把字段值规整为 ``str``（仅支持 str / int / float）。"""
    if value is None:
        raise PayloadCanonicalError(f"payload 字段 {field} 为 None")
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    raise PayloadCanonicalError(
        f"payload 字段 {field} 类型不被支持：{type(value).__name__}"
    )


def canonical_payload(meta: dict[str, Any]) -> bytes:
    """规范化 payload：固定字段序 + JSON 序列化 + UTF-8 + ``separators=(',', ':')``。

    字段顺序严格按 ``CANONICAL_PAYLOAD_FIELDS``：
        paragraph_id / signed_text / agent_id / prompt_hash / created_at。

    Args:
        meta: 字典；可包含其它键，但**仅**以上 5 个字段会被序列化进 payload。

    Returns:
        序列化后的 UTF-8 字节串。

    Raises:
        PayloadCanonicalError: 任一必填字段缺失或类型异常。
    """
    if not isinstance(meta, dict):
        raise PayloadCanonicalError(f"meta 必须为 dict，实际 {type(meta).__name__}")
    missing = [k for k in CANONICAL_PAYLOAD_FIELDS if k not in meta]
    if missing:
        raise PayloadCanonicalError(f"payload 缺字段：{missing}")
    payload_obj = {
        k: _coerce_str(meta[k], k) for k in CANONICAL_PAYLOAD_FIELDS
    }
    try:
        return json.dumps(
            payload_obj,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise PayloadCanonicalError(f"payload JSON 序列化失败：{exc}") from exc


# ---------------------------------------------------------------------------
# Ed25519 keygen / sign / verify
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KeyPair:
    """生成的 Ed25519 密钥对在磁盘上的路径与指纹。"""

    private_path: Path
    public_path: Path
    public_fp_hex: str  # SHA256(public_key DER) hex


def _now_ts_compact() -> str:
    """当前时间戳紧凑表示，用于 key 文件名（UTC）。形如 ``20260707T085000Z``。"""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _public_fp(public_key: Ed25519PublicKey) -> str:
    """计算公钥指纹 = SHA256(SubjectPublicKeyInfo DER) hex。"""
    der = public_key.public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return hashlib.sha256(der).hexdigest()


def pubkey_fingerprint_from_pem(pem_path: Union[str, Path]) -> str:
    """从 PEM 公钥文件计算指纹 = SHA256(SubjectPublicKeyInfo DER) hex。

    与 ``KeyPair.public_fp_hex`` 等价，便于在已落盘 key 上独立复算指纹。

    Args:
        pem_path: 公钥 PEM 文件路径。

    Returns:
        64 字符小写 hex 指纹。

    Raises:
        Ed25519Error: 文件读取失败 / PEM 解析失败。
    """
    pub = _load_public(Path(pem_path))
    return _public_fp(pub)


def ed25519_keygen(out_dir: Union[str, Path], ts: Union[str, None] = None) -> KeyPair:
    """生成 Ed25519 私钥 / 公钥对，落 PEM 文件。

    文件命名（PoC 演示用，不做生产级私钥轮转）：
        * 私钥: ``ed25519-{ts}.pem``
        * 公钥: ``ed25519-pub-{ts}.pem``

    Args:
        out_dir: 输出目录（不存在则自动创建）。
        ts: 时间戳字符串，默认 ``UTC now`` 的紧凑格式。

    Returns:
        ``KeyPair`` 实例，含私钥 / 公钥路径与公钥指纹。

    Raises:
        Ed25519Error: 落盘 / 序列化失败。
    """
    if ts is None:
        ts = _now_ts_compact()
    out = Path(out_dir)
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise Ed25519Error(f"创建目录失败：{out}：{exc}") from exc

    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()

    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=_DEFAULT_PEM_PRIVATE_TAG,
        encryption_algorithm=_DEFAULT_PEM_ENCRYPTION,
    )
    pub_pem = pub.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=_DEFAULT_PEM_PUBLIC_TAG,
    )

    priv_path = out / f"{_PRIV_PREFIX}{ts}.pem"
    pub_path = out / f"{_PUB_PREFIX}{ts}.pem"
    try:
        priv_path.write_bytes(priv_pem)
        pub_path.write_bytes(pub_pem)
    except OSError as exc:
        raise Ed25519Error(f"写密钥文件失败：{exc}") from exc

    return KeyPair(
        private_path=priv_path,
        public_path=pub_path,
        public_fp_hex=_public_fp(pub),
    )


def _load_private(path: Path) -> Ed25519PrivateKey:
    try:
        pem = path.read_bytes()
    except OSError as exc:
        raise Ed25519Error(f"读取私钥失败：{path}：{exc}") from exc
    try:
        return serialization.load_pem_private_key(pem, password=None)
    except (ValueError, TypeError) as exc:
        raise Ed25519Error(f"解析私钥失败：{path}：{exc}") from exc


def _load_public(path: Path) -> Ed25519PublicKey:
    try:
        pem = path.read_bytes()
    except OSError as exc:
        raise Ed25519Error(f"读取公钥失败：{path}：{exc}") from exc
    try:
        return serialization.load_pem_public_key(pem)
    except (ValueError, TypeError) as exc:
        raise Ed25519Error(f"解析公钥失败：{path}：{exc}") from exc


def ed25519_sign(
    priv_path: Union[str, Path],
    payload_bytes: Union[bytes, bytearray],
) -> str:
    """使用 ``priv_path`` 指向的 Ed25519 私钥对 ``payload_bytes`` 签名。

    Args:
        priv_path: 私钥 PEM 文件路径。
        payload_bytes: 待签名字节串。

    Returns:
        hex 字符串签名（Ed25519 默认 64 字节 → 128 字符 hex）。

    Raises:
        Ed25519Error: 私钥读取失败 / 签名失败。
    """
    if not isinstance(payload_bytes, (bytes, bytearray)):
        raise Ed25519Error(
            f"payload_bytes 必须为 bytes，实际 {type(payload_bytes).__name__}"
        )
    payload_bytes = bytes(payload_bytes)
    priv = _load_private(Path(priv_path))
    try:
        sig = priv.sign(payload_bytes)
    except Exception as exc:  # cryptography 内部异常透传
        raise Ed25519Error(f"Ed25519 签名失败：{exc}") from exc
    return sig.hex()


def ed25519_verify(
    pub_path: Union[str, Path],
    payload_bytes: Union[bytes, bytearray],
    signature_hex: str,
) -> bool:
    """使用 ``pub_path`` 指向的 Ed25519 公钥验签。

    Args:
        pub_path: 公钥 PEM 文件路径。
        payload_bytes: 被签名字节串。
        signature_hex: hex 字符串签名。

    Returns:
        ``True`` 表示签名有效；``False`` 表示签名无效或格式异常。

    Raises:
        Ed25519Error: 公钥读取失败 / signature_hex 格式异常（非 hex）。
    """
    if not isinstance(payload_bytes, (bytes, bytearray)):
        raise Ed25519Error(
            f"payload_bytes 必须为 bytes，实际 {type(payload_bytes).__name__}"
        )
    if not isinstance(signature_hex, str):
        raise Ed25519Error(
            f"signature_hex 必须为 str，实际 {type(signature_hex).__name__}"
        )
    payload_bytes = bytes(payload_bytes)
    try:
        sig = bytes.fromhex(signature_hex)
    except ValueError as exc:
        raise Ed25519Error(f"signature_hex 不是合法 hex：{exc}") from exc
    pub = _load_public(Path(pub_path))
    try:
        pub.verify(sig, payload_bytes)
        return True
    except Exception:  # InvalidSignature 等统一返回 False（不抛）
        return False