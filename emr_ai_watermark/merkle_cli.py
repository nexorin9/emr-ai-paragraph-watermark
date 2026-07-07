"""Merkle CLI 编排层（merkle_cli.py）。

设计要点
========

* **目标** — 把 ``merkle.py`` 的低阶 API（``build_from_jsonl`` / ``write_root`` /
  ``read_root`` / ``verify_chain_against_root``）包装成 2 个稳定的高阶函数
  ``merkle_build`` / ``merkle_verify`` 供 ``cli.py`` 与测试调用。
* **职责分离** — 本模块**不**重复实现任何 SM3 / 二叉树逻辑；只做参数校验 +
  编排 + 错误归一。
* **ts 解析** — ``merkle_build`` 接受 ``ts`` 可选，默认取 UTC today（YYYY-MM-DD）；
  ``merkle_verify`` 接受 ``ts`` 必选（必须能从 SQLite 读到对应锚定）。
* **错误归一** — 把 :class:`MerkleBuildError` / :class:`MerkleStorageError` /
  :class:`MerkleVerifyError` 与 ``ValueError``（非法 hex）都明确分类，避免调用方
  收到杂乱的异常类型。
* **反拟真纪律** — 本模块不读取 / 改写任何业务字段，仅锚定 SM3 根哈希；函数
  返回值都是结构化的根哈希 + 元数据，**不**包含段落原文 / actor_id / verdict。

CLI 子命令
==========

* ``watermark-merkle-build``  — 调用 :func:`merkle_build`
* ``watermark-merkle-verify`` — 调用 :func:`merkle_verify`

异常层级::

    MerkleCliError
    ├── MerkleCliConfigError  (参数非法 / ts 格式错 / root_hex 非法)
    ├── MerkleCliBuildError   (build_from_jsonl 失败 / SQLite 落盘失败)
    ├── MerkleCliVerifyError  (verify_chain 失败 / SQLite 查不到 ts)
    └── MerkleCliNotFoundError(ts 在 SQLite 中不存在)

复用说明
========

* 复用 :mod:`emr_ai_watermark.merkle` 的全部核心实现（SM3 leaf / 二叉树 / SQLite）
* 复用 :mod:`emr_ai_watermark.crypto` 的 sm3_hex 校验（间接通过 merkle.MerkleTree）
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from .merkle import (
    MerkleBuildError,
    MerkleStorageError,
    MerkleTree,
    MerkleVerifyError,
    MerkleVerifyResult,
)

_LOG = logging.getLogger("emr_ai_watermark.merkle_cli")

# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class MerkleCliError(Exception):
    """merkle_cli 模块通用异常基类。"""


class MerkleCliConfigError(MerkleCliError):
    """参数非法（ts 格式错 / root_hex 非 hex / 路径不存在）。"""


class MerkleCliBuildError(MerkleCliError):
    """build / 落盘失败。"""


class MerkleCliVerifyError(MerkleCliError):
    """verify 失败（含 build 失败、root mismatch 等）。"""


class MerkleCliNotFoundError(MerkleCliError):
    """SQLite 中找不到对应 ts 的锚定记录。"""


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MerkleBuildOutcome:
    """``merkle_build`` 返回值。"""

    root_hex: str
    ts: str
    leaf_count: int
    db_path: str
    source_jsonl: str
    created_at: str  # ISO 8601 UTC

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_hex": self.root_hex,
            "ts": self.ts,
            "leaf_count": self.leaf_count,
            "db_path": self.db_path,
            "source_jsonl": self.source_jsonl,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class MerkleVerifyOutcome:
    """``merkle_verify`` 返回值。"""

    ok: bool
    bad_index: int
    current_root_hex: str
    expected_root_hex: str
    total_leaves: int
    failure_reason: str
    ts: str  # 锚定键（YYYY-MM-DD）

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "bad_index": self.bad_index,
            "current_root_hex": self.current_root_hex,
            "expected_root_hex": self.expected_root_hex,
            "total_leaves": self.total_leaves,
            "failure_reason": self.failure_reason,
            "ts": self.ts,
        }

    def __bool__(self) -> bool:
        return self.ok


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _normalize_ts(ts: Optional[str]) -> str:
    """ts 规范化：默认 UTC today；非法格式抛 :class:`MerkleCliConfigError`。"""

    if ts is None:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if (
        not isinstance(ts, str)
        or len(ts) != 10
        or ts[4] != "-"
        or ts[7] != "-"
    ):
        raise MerkleCliConfigError(
            f"ts 必须为 YYYY-MM-DD 格式（10 字符），实际 {ts!r}"
        )
    try:
        year = int(ts[:4])
        month = int(ts[5:7])
        day = int(ts[8:10])
    except ValueError as exc:
        raise MerkleCliConfigError(f"ts 非数字 YYYY-MM-DD：{ts!r}：{exc}") from exc
    if not (1 <= month <= 12):
        raise MerkleCliConfigError(
            f"ts 月份越界 [1, 12]，实际 {month}（ts={ts!r}）"
        )
    if not (1 <= day <= 31):
        raise MerkleCliConfigError(
            f"ts 日期越界 [1, 31]，实际 {day}（ts={ts!r}）"
        )
    if year < 1900 or year > 2999:
        raise MerkleCliConfigError(
            f"ts 年份越界 [1900, 2999]，实际 {year}（ts={ts!r}）"
        )
    return ts


def _validate_root_hex(root_hex: str) -> str:
    """root_hex 校验：64 字符小写 hex。"""

    if not isinstance(root_hex, str) or not root_hex:
        raise MerkleCliConfigError("root_hex 必须为非空字符串")
    if len(root_hex) != 64:
        raise MerkleCliConfigError(
            f"root_hex 长度必须为 64 字符 hex，实际 {len(root_hex)}"
        )
    try:
        int(root_hex, 16)
    except ValueError as exc:
        raise MerkleCliConfigError(f"root_hex 非 hex 字符串：{exc}") from exc
    return root_hex.lower()


def _now_iso8601() -> str:
    """UTC now ISO 8601。"""

    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")


# ---------------------------------------------------------------------------
# merkle_build
# ---------------------------------------------------------------------------


def merkle_build(
    jsonl_path: Union[str, Path],
    db_path: Union[str, Path],
    ts: Optional[str] = None,
) -> MerkleBuildOutcome:
    """从审计 JSONL 构建 Merkle 树并写入 SQLite。

    Args:
        jsonl_path: 审计 JSONL 文件路径（每行一条记录）。
        db_path: SQLite 文件路径（不存在自动创建）。
        ts: YYYY-MM-DD 锚定键；默认 UTC today。

    Returns:
        :class:`MerkleBuildOutcome` 含 root_hex / leaf_count / ts / 路径。

    Raises:
        MerkleCliConfigError: ts 格式非法 / jsonl 不存在。
        MerkleCliBuildError: JSONL 解析失败 / SQLite 落盘失败 / 同 ts 已存在。
    """

    jsonl = Path(jsonl_path)
    if not jsonl.exists():
        raise MerkleCliConfigError(f"jsonl 不存在：{jsonl}")
    db = Path(db_path)
    ts_norm = _normalize_ts(ts)

    try:
        tree = MerkleTree.build_from_jsonl(jsonl_path=jsonl)
    except MerkleBuildError as exc:
        raise MerkleCliBuildError(f"merkle build 失败：{exc}") from exc

    try:
        root = tree.write_root(db_path=db, ts=ts_norm, source_jsonl=jsonl)
    except MerkleStorageError as exc:
        raise MerkleCliBuildError(f"merkle 落盘失败：{exc}") from exc

    outcome = MerkleBuildOutcome(
        root_hex=root,
        ts=ts_norm,
        leaf_count=len(tree),
        db_path=str(db),
        source_jsonl=str(jsonl),
        created_at=_now_iso8601(),
    )
    _LOG.info(
        "merkle_build: ts=%s root=%s... leaves=%d db=%s",
        ts_norm,
        root[:12],
        len(tree),
        db,
    )
    return outcome


# ---------------------------------------------------------------------------
# merkle_verify
# ---------------------------------------------------------------------------


def _lookup_root(db_path: Union[str, Path], ts: str) -> str:
    """从 SQLite ``merkle_roots`` 表查 ``root_hex``。

    Raises:
        MerkleCliNotFoundError: db 文件不存在 / ts 未命中。
        MerkleCliBuildError: SQLite 损坏。
    """

    db = Path(db_path)
    if not db.exists():
        raise MerkleCliNotFoundError(f"db 不存在：{db}")
    try:
        with sqlite3.connect(str(db)) as conn:
            row = conn.execute(
                "SELECT root_hex FROM merkle_roots WHERE ts = ?", (ts,)
            ).fetchone()
    except sqlite3.DatabaseError as exc:
        raise MerkleCliBuildError(f"SQLite 读取失败：{db}：{exc}") from exc
    if row is None:
        raise MerkleCliNotFoundError(f"db={db} 中无 ts={ts} 的锚定记录")
    return str(row[0])


def merkle_verify(
    jsonl_path: Union[str, Path],
    db_path: Union[str, Path],
    ts: str,
    *,
    expected_root_hex: Optional[str] = None,
) -> MerkleVerifyOutcome:
    """离线比对当前 JSONL 重建的根与 SQLite 历史根。

    Args:
        jsonl_path: 当前审计 JSONL 路径。
        db_path: SQLite 锚定库路径。
        ts: YYYY-MM-DD 锚定键（必须与 build 时一致）。
        expected_root_hex: 可选显式指定历史根；不传则查 SQLite。

    Returns:
        :class:`MerkleVerifyOutcome` 含 ok / bad_index / 两根对比 / total_leaves。

    Raises:
        MerkleCliConfigError: ts 格式非法 / jsonl 不存在 / root_hex 非法。
        MerkleCliNotFoundError: SQLite 中查不到 ts。
        MerkleCliVerifyError: merkle 树构建失败（非空跑不通）。
    """

    jsonl = Path(jsonl_path)
    if not jsonl.exists():
        raise MerkleCliConfigError(f"jsonl 不存在：{jsonl}")
    ts_norm = _normalize_ts(ts)

    if expected_root_hex is None:
        try:
            expected_root = _lookup_root(db_path=db_path, ts=ts_norm)
        except MerkleCliNotFoundError:
            raise
        except MerkleCliBuildError as exc:
            raise MerkleCliVerifyError(str(exc)) from exc
    else:
        expected_root = _validate_root_hex(expected_root_hex)

    try:
        result: MerkleVerifyResult = MerkleTree.verify_chain_against_root(
            jsonl_path=jsonl, root_hex=expected_root
        )
    except MerkleVerifyError as exc:
        raise MerkleCliVerifyError(f"merkle verify 失败：{exc}") from exc

    outcome = MerkleVerifyOutcome(
        ok=result.ok,
        bad_index=result.bad_index,
        current_root_hex=result.current_root_hex,
        expected_root_hex=result.expected_root_hex,
        total_leaves=result.total_leaves,
        failure_reason=result.failure_reason,
        ts=ts_norm,
    )
    _LOG.info(
        "merkle_verify: ts=%s ok=%s bad_index=%d total_leaves=%d",
        ts_norm,
        result.ok,
        result.bad_index,
        result.total_leaves,
    )
    return outcome


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


__all__ = [
    "MerkleBuildOutcome",
    "MerkleCliBuildError",
    "MerkleCliConfigError",
    "MerkleCliError",
    "MerkleCliNotFoundError",
    "MerkleCliVerifyError",
    "MerkleVerifyOutcome",
    "merkle_build",
    "merkle_verify",
]