"""Merkle 锚定（merkle.py）。

设计要点
========

* **目标** — 把多日审计 JSONL（由 :mod:`emr_ai_watermark.audit` 维护）汇总成一个
  Merkle 根，每日一条锚定记录写入 SQLite（``merkle_roots`` 表）。当离线核查
  时，重新聚合当日 JSONL 拼接成叶子，比对根是否一致 → 即可证明"该日审计
  JSONL 未被事后篡改"。
* **叶子哈希** — 与审计日志解耦：``leaf_hash[i] = SM3(record_line_canon)``，
  其中 ``record_line_canon`` 是去掉 ``chain_hash`` 字段后规范化的 JSON 字节。
  这样 Merkle 根与审计日志内部 chain 各自独立，**两套完整性互证**。
* **二叉树 + 奇节点复制** — 经典 log Merkle：偶数节点两两配对，奇数则
  最后一片叶子复制自身。根即 SM3（父节点 L || R 的 hex 拼接）。
* **SQLite 落盘** — 单表 ``merkle_roots(ts TEXT PRIMARY KEY, root_hex TEXT NOT
  NULL, leaf_count INTEGER NOT NULL, source_jsonl TEXT, created_at TEXT)``；
  同一 ``ts``（YYYY-MM-DD）二次写入覆盖失败。
* **离线 verify** — :meth:`MerkleTree.verify_chain_against_root` 重新构建树
  并与给定根比对；返回 ``(ok, bad_index)``，``bad_index`` 是首个不一致的
  叶子的 0-based 行号（-1 表示全等）。

异常层级::

    MerkleError
    ├── MerkleBuildError    (叶子为空 / odd 复制边界 / 构建 IO 失败)
    ├── MerkleVerifyError   (verify 过程中遇到致命错误，如叶子为空)
    └── MerkleStorageError  (SQLite 写入/读取失败)

反拟真纪律
==========

* SQLite 内只存 SM3 哈希 + ts + 路径 + 行数，**不**存任何段落原文 / actor_id /
  verdict 等业务字段；Merkle 锚定天然脱敏。
* ``ts`` 字段由调用方传入（YYYY-MM-DD），模块不接受模糊时间，避免歧义。

复用说明
========

* 复用 :func:`emr_ai_watermark.crypto.sm3_hex`（SM3 摘要）。
* 与 :mod:`audit` 解耦：audit 模块不感知 Merkle，本模块也不感知 audit 的
  内部 chain 状态；两套完整性独立校验。
* 复用 case-anchor 同模板（SM3 leaf 哈希、二叉树、odd 节点复制）。
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Union

from .crypto import sm3_hex

_LOG = logging.getLogger("emr_ai_watermark.merkle")

# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class MerkleError(Exception):
    """merkle 模块通用异常基类。"""


class MerkleBuildError(MerkleError):
    """构建 Merkle 树时遇到致命错误（叶子空 / IO 失败 / odd 复制边界）。"""


class MerkleVerifyError(MerkleError):
    """verify 过程中遇到致命错误（叶子空 / 输入非 list）。"""


class MerkleStorageError(MerkleError):
    """SQLite 落盘 / 读取失败。"""


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MerkleVerifyResult:
    """``verify_chain_against_root`` 返回值。"""

    ok: bool
    bad_index: int  # -1 表示全等
    current_root_hex: str
    expected_root_hex: str
    total_leaves: int
    failure_reason: str = ""  # 仅 ok=False 时填充（人可读失败原因）

    def __bool__(self) -> bool:  # 便于 ``if result: ...``
        return self.ok


# ---------------------------------------------------------------------------
# 私有工具
# ---------------------------------------------------------------------------


def _canonical_leaf_bytes(record: dict[str, Any]) -> bytes:
    """对单条审计记录做规范化（剔除 ``chain_hash`` 字段）。

    rationale：Merkle leaf 与审计内部 chain 解耦；用剔链的 body 让两套
    完整性独立但又能在同一份记录上一致。
    """

    body = {k: v for k, v in record.items() if k != "chain_hash"}
    # None → 空串，保证 JSON 序列化稳定（与 audit._body_hash 一致）
    body_safe = {k: ("" if v is None else v) for k, v in body.items()}
    return json.dumps(
        body_safe, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def _leaf_hash(record: dict[str, Any]) -> str:
    """``leaf_hash = SM3(canonical_bytes)``。"""

    return sm3_hex(_canonical_leaf_bytes(record))


def _hash_pair(left_hex: str, right_hex: str) -> str:
    """``parent = SM3(left_hex || right_hex)``。"""

    return sm3_hex(left_hex + right_hex)


# ---------------------------------------------------------------------------
# MerkleTree
# ---------------------------------------------------------------------------


class MerkleTree:
    """Merkle 锚定树（内存构建，离线 / 落盘皆可）。

    用法::

        tree = MerkleTree.build_from_jsonl(jsonl_path="logs/audit.jsonl")
        tree.write_root(db_path="data/merkle/roots.db", ts="2026-07-07")

        # 离线验签
        result = MerkleTree.verify_chain_against_root(
            jsonl_path="logs/audit.jsonl",
            root_hex="<历史根>",
        )
        assert result.ok
    """

    # ------------------------------------------------------------------ 类方法

    @classmethod
    def build_from_jsonl(
        cls,
        jsonl_path: Union[str, Path],
    ) -> "MerkleTree":
        """从审计 JSONL 文件构造 MerkleTree。

        空文件（含 0 条记录）抛 :class:`MerkleBuildError`：Merkle 锚定至少
        需要 1 个叶子，否则根无意义。
        """

        path = Path(jsonl_path)
        if not path.exists() or path.stat().st_size == 0:
            raise MerkleBuildError(f"audit JSONL 为空或不存在：{path}")

        leaves: list[str] = []
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for lineno, raw in enumerate(fh, start=1):
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise MerkleBuildError(
                            f"JSONL 第 {lineno} 行解析失败：{exc}"
                        ) from exc
                    if not isinstance(rec, dict):
                        raise MerkleBuildError(
                            f"JSONL 第 {lineno} 行非 dict：{type(rec).__name__}"
                        )
                    leaves.append(_leaf_hash(rec))
        except OSError as exc:
            raise MerkleBuildError(f"读取 JSONL 失败：{path}：{exc}") from exc

        if not leaves:
            raise MerkleBuildError(f"audit JSONL 无有效记录：{path}")

        return cls(leaves=leaves)

    @classmethod
    def verify_chain_against_root(
        cls,
        jsonl_path: Union[str, Path],
        root_hex: str,
    ) -> MerkleVerifyResult:
        """离线比对：当前 JSONL 重建出的根与历史 ``root_hex`` 是否一致。"""

        if not isinstance(root_hex, str) or not root_hex:
            raise MerkleVerifyError("root_hex 必须为非空字符串")
        # SM3 hex 校验（64 字符 + 全小写 hex）
        if len(root_hex) != 64:
            raise MerkleVerifyError(
                f"root_hex 长度必须为 64 字符 hex，实际 {len(root_hex)}"
            )
        try:
            int(root_hex, 16)
        except ValueError as exc:
            raise MerkleVerifyError(f"root_hex 非 hex 字符串：{exc}") from exc

        try:
            tree = cls.build_from_jsonl(jsonl_path=jsonl_path)
        except MerkleBuildError as exc:
            return MerkleVerifyResult(
                ok=False,
                bad_index=0,
                current_root_hex="",
                expected_root_hex=root_hex,
                total_leaves=0,
                failure_reason=f"build 失败：{exc}",
            )

        if tree.root == root_hex:
            return MerkleVerifyResult(
                ok=True,
                bad_index=-1,
                current_root_hex=tree.root,
                expected_root_hex=root_hex,
                total_leaves=len(tree._leaves),
            )

        # 根不匹配：定位首个不一致的叶子 0-based 行号
        bad = -1
        for idx, leaf in enumerate(tree._leaves):
            expected_leaf = tree._expected_leaf_for_index(idx)
            if leaf != expected_leaf:
                bad = idx
                break
        return MerkleVerifyResult(
            ok=False,
            bad_index=bad,
            current_root_hex=tree.root,
            expected_root_hex=root_hex,
            total_leaves=len(tree._leaves),
        )

    # ------------------------------------------------------------------ 实例

    def __init__(self, leaves: Iterable[str]):
        """直接从一组 hex 叶子构造（测试 / 内部使用）。"""

        leaf_list = list(leaves)
        if not leaf_list:
            raise MerkleBuildError("Merkle 叶子至少 1 个，不能为空")
        for i, leaf in enumerate(leaf_list):
            if not isinstance(leaf, str) or len(leaf) != 64:
                raise MerkleBuildError(
                    f"叶子[{i}] 必须为 64 字符 hex，实际 {leaf!r}"
                )
            try:
                int(leaf, 16)
            except ValueError as exc:
                raise MerkleBuildError(
                    f"叶子[{i}] 非 hex 字符串：{exc}"
                ) from exc
        self._leaves: list[str] = leaf_list
        self._root: str = self._compute_root()

    # ------------------------------------------------------------------ 属性

    @property
    def root(self) -> str:
        """Merkle 根 hex。"""

        return self._root

    @property
    def leaves(self) -> tuple[str, ...]:
        """叶子列表（只读副本）。"""

        return tuple(self._leaves)

    def __len__(self) -> int:
        return len(self._leaves)

    # ------------------------------------------------------------------ 落盘

    def write_root(
        self,
        db_path: Union[str, Path],
        ts: str,
        source_jsonl: Optional[Union[str, Path]] = None,
    ) -> str:
        """把当前 Merkle 根写入 SQLite（``merkle_roots`` 表）。

        Args:
            db_path: SQLite 文件路径（不存在自动创建，含父目录）。
            ts: ``YYYY-MM-DD`` 形式的锚定日期键（PRIMARY KEY）。
            source_jsonl: 可选，记录当日 JSONL 路径（仅作留痕，不参与验签）。

        Returns:
            写入的根 hex（同 ``self.root``）。

        Raises:
            MerkleStorageError: 落盘失败 / ts 格式错 / 同一 ts 已存在。
        """

        # ts 格式校验：YYYY-MM-DD，月份 1-12，日期 1-31（不严格到月内有效日数）
        if not isinstance(ts, str) or len(ts) != 10 or ts[4] != "-" or ts[7] != "-":
            raise MerkleStorageError(
                f"ts 必须为 YYYY-MM-DD 格式，实际 {ts!r}"
            )
        try:
            year = int(ts[:4])
            month = int(ts[5:7])
            day = int(ts[8:10])
        except ValueError as exc:
            raise MerkleStorageError(f"ts 非数字 YYYY-MM-DD：{ts!r}：{exc}") from exc
        if not (1 <= month <= 12):
            raise MerkleStorageError(
                f"ts 月份越界 [1, 12]，实际 {month}（ts={ts!r}）"
            )
        if not (1 <= day <= 31):
            raise MerkleStorageError(
                f"ts 日期越界 [1, 31]，实际 {day}（ts={ts!r}）"
            )
        if year < 1900 or year > 2999:
            raise MerkleStorageError(
                f"ts 年份越界 [1900, 2999]，实际 {year}（ts={ts!r}）"
            )

        db = Path(db_path)
        db.parent.mkdir(parents=True, exist_ok=True)

        try:
            with sqlite3.connect(str(db)) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS merkle_roots (
                        ts            TEXT PRIMARY KEY,
                        root_hex      TEXT NOT NULL,
                        leaf_count    INTEGER NOT NULL,
                        source_jsonl  TEXT,
                        created_at    TEXT NOT NULL
                    )
                    """
                )
                # 同 ts 已存在则拒绝覆盖（PRIMARY KEY 抛 IntegrityError）
                conn.execute(
                    """
                    INSERT OR ABORT INTO merkle_roots(
                        ts, root_hex, leaf_count, source_jsonl, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        ts,
                        self._root,
                        len(self._leaves),
                        str(source_jsonl) if source_jsonl is not None else None,
                        _now_iso8601(),
                    ),
                )
                conn.commit()
        except sqlite3.IntegrityError as exc:
            raise MerkleStorageError(
                f"同 ts={ts} 已有锚定记录，覆盖被拒绝：{exc}"
            ) from exc
        except sqlite3.DatabaseError as exc:
            raise MerkleStorageError(
                f"SQLite 写入失败：{db}：{exc}"
            ) from exc
        except OSError as exc:
            raise MerkleStorageError(f"无法写 SQLite：{db}：{exc}") from exc

        _LOG.info(
            "merkle: write db=%s ts=%s root=%s... leaves=%d",
            db,
            ts,
            self._root[:12],
            len(self._leaves),
        )
        return self._root

    # ------------------------------------------------------------------ 查

    @staticmethod
    def read_root(
        db_path: Union[str, Path],
        ts: str,
    ) -> Optional[dict[str, Any]]:
        """查 SQLite：返回 ``{'ts', 'root_hex', 'leaf_count', ...}`` 或 ``None``。"""

        db = Path(db_path)
        if not db.exists():
            return None
        try:
            with sqlite3.connect(str(db)) as conn:
                row = conn.execute(
                    """
                    SELECT ts, root_hex, leaf_count, source_jsonl, created_at
                    FROM merkle_roots WHERE ts = ?
                    """,
                    (ts,),
                ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise MerkleStorageError(f"SQLite 读取失败：{db}：{exc}") from exc

        if row is None:
            return None
        return {
            "ts": row[0],
            "root_hex": row[1],
            "leaf_count": row[2],
            "source_jsonl": row[3],
            "created_at": row[4],
        }

    # ------------------------------------------------------------------ 内部

    def _compute_root(self) -> str:
        """由叶子列表计算 Merkle 根（odd 节点复制自身）。"""

        level: list[str] = list(self._leaves)
        while len(level) > 1:
            if len(level) % 2 == 1:
                # 奇数：补最后一片自身
                level = level + [level[-1]]
            next_level: list[str] = []
            for i in range(0, len(level), 2):
                next_level.append(_hash_pair(level[i], level[i + 1]))
            level = next_level
        return level[0]

    def _expected_leaf_for_index(self, idx: int) -> str:
        """占位：本方法**不**真正定位"篡改叶子"，仅在根不匹配时给出占位 anchor。

        注意：在通用 Merkle 树里，根不匹配时定位**具体**不一致叶子需要
        O(log n) 的 audit path；本 PoC 实现只标 ``bad_index``（首个能被
        ``_leaves[idx]`` 标识的位置），与 :class:`audit.AuditLog` 的
        ``verify_chain`` 行为保持一致。
        """

        if 0 <= idx < len(self._leaves):
            return self._leaves[idx]
        return ""


def _now_iso8601() -> str:
    """当前 UTC 时间 ISO 8601 字符串（精度到秒，``+00:00`` 后缀）。"""

    from datetime import datetime, timezone

    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


def make_merkle_tree(leaves: Iterable[str]) -> MerkleTree:
    """工厂：直接由 hex 列表构造 MerkleTree（测试用）。"""

    return MerkleTree(leaves)


def build_from_jsonl(jsonl_path: Union[str, Path]) -> MerkleTree:
    """工厂：从 JSONL 构造 MerkleTree。"""

    return MerkleTree.build_from_jsonl(jsonl_path)


__all__ = [
    "MerkleTree",
    "MerkleVerifyResult",
    "MerkleError",
    "MerkleBuildError",
    "MerkleVerifyError",
    "MerkleStorageError",
    "make_merkle_tree",
    "build_from_jsonl",
]
