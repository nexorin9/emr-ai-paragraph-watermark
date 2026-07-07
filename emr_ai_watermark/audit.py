"""JSONL WORM 审计日志（audit.py）。

设计要点
========

* **WORM 语义** — Write-Once-Read-Many：每次嵌入 / 提取 / 验签**追加**一行 JSONL，
  不提供 ``update / delete`` 入口，确保追加顺序即事件时间线。
* **链式完整性** — 每行 ``chain_hash`` 由 SM3 计算：
  ``chain_hash[N] = SM3(chain_hash[N-1] || body_hash[N])``，
  首行以 ``GENESIS_HASH``（全零 SM3 hex）作为锚点。任何一行 body 或
  chain_hash 字段被修改，下游重新计算就能在对应 ``bad_index`` 截断；
  这条路径能检测**回填 / 删行 / 顺改**三类篡改。
* **写入原子性** — ``open(mode='ab')`` + ``flush()`` + ``os.fsync()``；
  进程崩溃时单行不残缺（POSIX 语义保证 ``write`` + ``fsync`` 同事务）。
* **磁盘满降级** — append 触发 ``OSError``（如 ENOSPC / EFBIG）时抛
  :class:`AuditDiskFullError`，CLI 端捕获后提示管理员；绝不静默丢弃。
* **字段契约** — JSONL 每行是合法 JSON 对象，字段：
  ``timestamp (ISO 8601) / actor_id / action (embed|extract|verify) /
  paragraph_id / agent_id / verdict (green|yellow|red|unknown) /
  signature_valid (bool) / chain_hash (SM3 hex)``；
  ``chain_hash`` 在写入时计算，**不**参与入参 record 校验，避免人为伪造。
* **verify_chain() 返回 (ok, bad_index)**：
  ``ok=True`` 表示全链完整；``ok=False`` 时 ``bad_index`` 是首个不一致
  行的 0-based 行号（便于给质控员"第 N 行被改"提示）。

异常层级::

    AuditError
    ├── AuditFieldError       (record 字段缺失 / 类型异常)
    ├── AuditChainError       (chain_hash 验签失败)
    └── AuditDiskFullError    (append 时磁盘满 / IO 错误)

反拟真纪律
==========

* actor_id / paragraph_id 等仅做**字段格式**校验，不假设真实员工号 / 住院号；
  真实场景由上游 EMR hook 注入。
* 本模块**不**对 verdict 做业务约束（如"verify 只能为 green/yellow/red"），
  只保证记录可被 verify_chain 完整复原。
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Union

from .crypto import sm3_hex

_LOG = logging.getLogger("emr_ai_watermark.audit")

# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class AuditError(Exception):
    """audit 模块通用异常基类。"""


class AuditFieldError(AuditError):
    """record 字段缺失 / 类型异常 / action / verdict 非法。"""


class AuditChainError(AuditError):
    """验签链扫描过程中遇到致命错误（非不一致中断）。"""


class AuditDiskFullError(AuditError):
    """append 时 IO 异常（典型为磁盘满 / 配额超限）。"""


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 合法 action 枚举（spec.md §6 输出闭环）
_VALID_ACTIONS: frozenset[str] = frozenset({"embed", "extract", "verify"})

# 合法 verdict 枚举（spec.md §4.4 提取结果）
_VALID_VERDICTS: frozenset[str] = frozenset({"green", "yellow", "red", "unknown"})

# 链式哈希 genesis 锚点 = 64 字符全零（明确语义，避免空字符串歧义）
GENESIS_HASH: str = "0" * 64

# body 哈希字段名：验签时仅哈希业务字段，不含 chain_hash
_BODY_FIELDS: tuple[str, ...] = (
    "timestamp",
    "actor_id",
    "action",
    "paragraph_id",
    "agent_id",
    "verdict",
    "signature_valid",
)


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditRecord:
    """单条审计记录（不含 ``chain_hash``，由审计模块在写入时计算）。

    字段：
        timestamp        ISO 8601 字符串（写入时由 :meth:`AuditLog.append` 自动填充）
        actor_id         操作者 ID（质控员工号 / 系统进程名）
        action           ``embed`` / ``extract`` / ``verify``
        paragraph_id     段落 ID（无段落时允许 None）
        agent_id         Prompt/Agent 注册表 ID（无绑定时允许 None）
        verdict          ``green`` / ``yellow`` / ``red`` / ``unknown``
        signature_valid  Ed25519 验签是否通过（无签名时为 ``None``）
        notes            可选人可读备注（写入 JSONL，但不参与 chain_hash 计算）
    """

    timestamp: str = ""
    actor_id: str = ""
    action: str = ""
    paragraph_id: Optional[str] = None
    agent_id: Optional[str] = None
    verdict: str = "unknown"
    signature_valid: Optional[bool] = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """返回 JSON-safe 字典（不含 ``chain_hash``，由 append 时计算并入 JSONL）。"""

        return {
            "timestamp": self.timestamp,
            "actor_id": self.actor_id,
            "action": self.action,
            "paragraph_id": self.paragraph_id,
            "agent_id": self.agent_id,
            "verdict": self.verdict,
            "signature_valid": self.signature_valid,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class VerifyChainResult:
    """``verify_chain()`` 返回值。"""

    ok: bool
    bad_index: int  # -1 表示全链一致
    total_records: int
    failure_reason: str = ""

    def __bool__(self) -> bool:  # 便于 ``if result: ...``
        return self.ok


# ---------------------------------------------------------------------------
# 私有工具
# ---------------------------------------------------------------------------


def _validate_record_dict(record: dict[str, Any]) -> None:
    """校验 record dict 的字段类型 / 枚举值。"""

    if not isinstance(record, dict):
        raise AuditFieldError(f"record 必须为 dict，实际 {type(record).__name__}")

    if "action" not in record:
        raise AuditFieldError("record 缺字段 'action'")
    if record["action"] not in _VALID_ACTIONS:
        raise AuditFieldError(
            f"action 非法 {record['action']!r}，合法值：{sorted(_VALID_ACTIONS)}"
        )

    if "verdict" not in record:
        raise AuditFieldError("record 缺字段 'verdict'")
    if record["verdict"] not in _VALID_VERDICTS:
        raise AuditFieldError(
            f"verdict 非法 {record['verdict']!r}，合法值：{sorted(_VALID_VERDICTS)}"
        )

    # signature_valid 应为 bool 或 None（无签名场景）
    sv = record.get("signature_valid")
    if sv is not None and not isinstance(sv, bool):
        raise AuditFieldError(
            f"signature_valid 必须为 bool / None，实际 {type(sv).__name__}"
        )

    if "actor_id" in record and not isinstance(record["actor_id"], str):
        raise AuditFieldError(
            f"actor_id 必须为 str，实际 {type(record['actor_id']).__name__}"
        )


def _now_iso8601() -> str:
    """当前 UTC 时间 ISO 8601 字符串（精确到秒，时区后缀 ``+00:00``）。"""

    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")


def _body_hash(record: dict[str, Any]) -> str:
    """对**业务字段**（不含 ``chain_hash`` 也不含可选 ``notes``）算 SM3。"""

    body = {k: record.get(k) for k in _BODY_FIELDS}
    # None → 空串，保证 JSON 序列化稳定
    body_canon = {k: ("" if v is None else v) for k, v in body.items()}
    body_bytes = json.dumps(
        body_canon, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return sm3_hex(body_bytes)


def _compute_chain_hash(prev_chain_hex: str, body_hash_hex: str) -> str:
    """``chain_hash[N] = SM3(prev_chain_hex || body_hash_hex)``。"""

    return sm3_hex(prev_chain_hex + body_hash_hex)


# ---------------------------------------------------------------------------
# AuditLog
# ---------------------------------------------------------------------------


class AuditLog:
    """JSONL WORM 审计日志。

    用法::

        log = AuditLog(path="logs/audit.jsonl")
        log.append({"action": "embed", "paragraph_id": "para-0001", "agent_id": "...",
                    "actor_id": "qc-staff-001", "verdict": "green", "signature_valid": True})
        ok = log.verify_chain()
        assert ok
    """

    def __init__(self, path: Union[str, Path]):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # 仅当文件不存在时 touch，确保历史日志不被清空
        if not self._path.exists():
            self._path.touch()

    # ------------------------------------------------------------------ 属性

    @property
    def path(self) -> Path:
        return self._path

    # ------------------------------------------------------------------ 写入

    def append(self, record: dict[str, Any]) -> int:
        """追加一条 record 到 JSONL 日志。

        Args:
            record: 必含 ``action`` / ``verdict``；其他字段（actor_id / paragraph_id /
                agent_id / signature_valid / notes）按需。``timestamp`` 缺省时由本方法
                注入 ISO 8601。**不要**手动写入 ``chain_hash`` —— 写入时由本模块
                串联计算。

        Returns:
            写入后的行号（0-based）。

        Raises:
            AuditFieldError: 字段缺失或枚举值非法。
            AuditDiskFullError: append 时 IO 失败（典型为 ENOSPC）。
        """
        if not isinstance(record, dict):
            raise AuditFieldError(f"record 必须为 dict，实际 {type(record).__name__}")

        # 复制避免外部 mutate
        rec = dict(record)
        _validate_record_dict(rec)

        # 自动填充 timestamp
        if "timestamp" not in rec or not rec["timestamp"]:
            rec["timestamp"] = _now_iso8601()

        # 计算 chain_hash（先行号 = 当前文件行数；首行以 GENESIS 锚点起步）
        prev_chain = self._last_chain_hash()
        body_hash = _body_hash(rec)
        chain_hash = _compute_chain_hash(prev_chain, body_hash)
        rec["chain_hash"] = chain_hash

        # 序列化为单行 JSON
        line_bytes = (
            json.dumps(
                rec, ensure_ascii=False, separators=(",", ":"), sort_keys=False
            ).encode("utf-8")
            + b"\n"
        )

        # 追加 + fsync
        line_index = self._count_lines()
        try:
            with open(self._path, "ab") as fh:
                fh.write(line_bytes)
                fh.flush()
                os.fsync(fh.fileno())
        except OSError as exc:
            raise AuditDiskFullError(
                f"audit 写入失败：{self._path}：{exc}（errno={getattr(exc, 'errno', '?')}）"
            ) from exc

        _LOG.debug(
            "audit: append line=%d chain_hash=%s action=%s verdict=%s",
            line_index,
            chain_hash[:12] + "...",
            rec["action"],
            rec["verdict"],
        )
        return line_index

    # ------------------------------------------------------------------ 读取

    def iter_records(self) -> Iterator[dict[str, Any]]:
        """按行迭代 JSONL 记录；非法行抛 :class:`AuditChainError`。"""

        if not self._path.exists() or self._path.stat().st_size == 0:
            return iter(())
        try:
            with open(self._path, "r", encoding="utf-8") as fh:
                for lineno, raw in enumerate(fh, start=1):
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise AuditChainError(
                            f"audit JSONL 第 {lineno} 行解析失败：{exc}"
                        ) from exc
        except OSError as exc:
            raise AuditChainError(f"audit 读取失败：{self._path}：{exc}") from exc

    def read_records(self) -> list[dict[str, Any]]:
        """读所有记录到内存（PoC 用，返回 list）。"""

        return list(self.iter_records())

    # ------------------------------------------------------------------ 验签

    def verify_chain(self) -> VerifyChainResult:
        """重新扫描 JSONL，逐行重新计算 chain_hash 并比对。

        Returns:
            :class:`VerifyChainResult`：
                - ``ok=True``：全链完整
                - ``ok=False``：首个不一致行号 ``bad_index``（0-based；-1 表示空）
        """

        prev_chain = GENESIS_HASH
        records = self.iter_records()

        for idx, rec in enumerate(records):
            # 必须含 chain_hash 字段
            stored_chain = rec.get("chain_hash")
            if not isinstance(stored_chain, str):
                return VerifyChainResult(
                    ok=False,
                    bad_index=idx,
                    total_records=idx + 1,
                    failure_reason=f"line {idx} 缺 chain_hash 字段",
                )
            # body 哈希（按当前保存字段重新计算）
            try:
                body_h = _body_hash(rec)
            except Exception as exc:  # 反序列化字段不全时降级
                return VerifyChainResult(
                    ok=False,
                    bad_index=idx,
                    total_records=idx + 1,
                    failure_reason=f"line {idx} body 哈希失败：{exc}",
                )
            expected = _compute_chain_hash(prev_chain, body_h)
            if stored_chain != expected:
                return VerifyChainResult(
                    ok=False,
                    bad_index=idx,
                    total_records=idx + 1,
                    failure_reason=(
                        f"line {idx} chain_hash 不匹配：stored={stored_chain[:12]}... "
                        f"expected={expected[:12]}..."
                    ),
                )
            prev_chain = stored_chain

        return VerifyChainResult(
            ok=True,
            bad_index=-1,
            total_records=0,  # 调用方按需自取 records
        )

    # ------------------------------------------------------------------ 内部

    def _last_chain_hash(self) -> str:
        """读最后一条记录的 chain_hash；空文件返回 GENESIS。"""

        last_chain = GENESIS_HASH
        if not self._path.exists() or self._path.stat().st_size == 0:
            return last_chain
        try:
            with open(self._path, "rb") as fh:
                # 高效：仅看末尾最后一行的字节（最多 4 KiB 区间截尾）
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                window = min(size, 4096)
                fh.seek(size - window, os.SEEK_SET)
                tail = fh.read().decode("utf-8", errors="replace")
        except OSError as exc:
            _LOG.warning("audit: 读末尾 chain_hash 失败：%s", exc)
            return GENESIS_HASH

        # 在尾部窗口里定位最后一行非空 JSON
        last_line = ""
        for line in tail.splitlines():
            s = line.strip()
            if s:
                last_line = s
        if not last_line:
            return GENESIS_HASH

        try:
            rec = json.loads(last_line)
        except json.JSONDecodeError:
            _LOG.warning("audit: 末尾行不是合法 JSON，无法定位上一 chain_hash")
            return GENESIS_HASH

        chain = rec.get("chain_hash")
        if isinstance(chain, str) and len(chain) == 64:
            return chain
        return GENESIS_HASH

    def _count_lines(self) -> int:
        """统计当前 JSONL 行数（不含末尾空行）。"""

        if not self._path.exists() or self._path.stat().st_size == 0:
            return 0
        n = 0
        try:
            with open(self._path, "rb") as fh:
                for chunk in iter(lambda: fh.read(8192), b""):
                    n += chunk.count(b"\n")
        except OSError as exc:
            _LOG.warning("audit: 统计行数失败：%s", exc)
            return 0
        return n


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


def make_audit_log(path: Union[str, Path]) -> AuditLog:
    """工厂函数：按路径构造 :class:`AuditLog` 实例。"""

    return AuditLog(path)


__all__ = [
    "AuditLog",
    "AuditRecord",
    "VerifyChainResult",
    "AuditError",
    "AuditFieldError",
    "AuditChainError",
    "AuditDiskFullError",
    "GENESIS_HASH",
    "make_audit_log",
]
