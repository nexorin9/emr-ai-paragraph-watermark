"""Prompt / Agent 注册中心（registry.py）。

设计要点
========

* **数据契约** — :class:`RegistryEntry` 与 ``data/registry.yaml`` 字段一一对应：
  ``agent_id / role / department / prompt_version / prompt_hash /
  training_cutoff_month / model_family / notes``；
  ``agent_id`` 全局唯一，``prompt_hash`` 必须为 64 字符小写 SM3 hex。
* **加载策略** — :class:`PromptRegistry` 启动时从 YAML 文件读取
  ``agents:`` 列表，按 ``agent_id`` 建立 ``dict[str, RegistryEntry]`` 索引；
  字段缺失或类型异常抛 :class:`RegistryFieldError`。
* **核心 API**：
  - ``register(entry)`` — 新增或覆盖；同 ID 重复 register 视为覆盖并
    记 warning 日志（保留审计可追溯性，由 audit 模块另行登记）。
  - ``lookup(agent_id) -> RegistryEntry`` — 未找到抛 :class:`NotRegistered`。
  - ``list() -> list[RegistryEntry]`` — 按 ``agent_id`` 字典序返回。
  - ``reload_from_disk() -> int`` — 重新加载 YAML，返回加载条目数；
    原内存状态被覆盖。
  - ``as_dict() / to_yaml()`` — 序列化（便于 audit / report 复用）。
* **持久化** — ``save_to_disk(path=None)`` 可写回 YAML，默认覆盖原文件；
  采用与 data/registry.yaml 一致的 UTF-8 + ``allow_unicode=True`` + 默认 flow。
* **YAML 依赖** — 使用 ``pyyaml``；不可用时 import 阶段抛 ``ImportError``。

异常层级::

    RegistryError
    ├── NotRegistered                (lookup 找不到 agent_id)
    ├── RegistryFieldError           (字段缺失 / 类型异常)
    ├── RegistryDuplicateError       (单实例内部 data race，PoC 暂未启用)
    └── RegistryFileError            (YAML 解析失败 / 文件不可读)

反拟真纪律
==========

* prompt_hash 字段**仅做格式校验**（64 字符小写 hex），不做"真实 SM3
  计算结果"假设；data/registry.yaml 中的占位 hash 与本模块互不耦合。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Union

import yaml

_LOG = logging.getLogger("emr_ai_watermark.registry")

# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class RegistryError(Exception):
    """registry 模块通用异常基类。"""


class NotRegistered(RegistryError):
    """``lookup(agent_id)`` 未命中。"""


class RegistryFieldError(RegistryError):
    """YAML 字段缺失 / 类型异常 / prompt_hash 格式不合法。"""


class RegistryFileError(RegistryError):
    """YAML 文件不可读 / 解析失败。"""


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 必填字段（顺序与 YAML 写入顺序一致，便于 diff 友好）
REQUIRED_FIELDS: tuple[str, ...] = (
    "agent_id",
    "role",
    "department",
    "prompt_version",
    "prompt_hash",
    "training_cutoff_month",
)

# 可选字段
OPTIONAL_FIELDS: tuple[str, ...] = ("model_family", "notes")

# 顶层元信息字段（不属于单个 entry）
META_FIELDS: tuple[str, ...] = ("registry_version", "generated_at", "generated_by")

# prompt_hash 格式：64 字符小写 hex（SM3 输出）
_PROMPT_HASH_RE = re.compile(r"^[0-9a-f]{64}$")

# training_cutoff_month 格式：YYYY-MM
_CUTOFF_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegistryEntry:
    """单个 agent 注册项（frozen，便于做 dict key / hash）。"""

    agent_id: str
    role: str
    department: str
    prompt_version: str
    prompt_hash: str
    training_cutoff_month: str
    model_family: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        # 字段非空校验（frozen=True 不能 setattr，所以错误在 init 期抛出）
        for fname in REQUIRED_FIELDS:
            value = getattr(self, fname)
            if not isinstance(value, str) or not value:
                raise RegistryFieldError(
                    f"RegistryEntry.{fname} 必须为非空字符串，实际 {value!r}"
                )
        if not _PROMPT_HASH_RE.match(self.prompt_hash):
            raise RegistryFieldError(
                f"RegistryEntry.prompt_hash 必须为 64 字符小写 hex，实际 "
                f"{self.prompt_hash!r}"
            )
        if not _CUTOFF_RE.match(self.training_cutoff_month):
            raise RegistryFieldError(
                f"RegistryEntry.training_cutoff_month 必须为 YYYY-MM 格式，"
                f"实际 {self.training_cutoff_month!r}"
            )

    def to_dict(self) -> dict[str, str]:
        return {
            "agent_id": self.agent_id,
            "role": self.role,
            "department": self.department,
            "prompt_version": self.prompt_version,
            "prompt_hash": self.prompt_hash,
            "training_cutoff_month": self.training_cutoff_month,
            "model_family": self.model_family,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# 注册中心
# ---------------------------------------------------------------------------


class PromptRegistry:
    """Prompt/Agent 注册中心（基于 YAML 文件）。"""

    def __init__(
        self,
        path: Union[str, Path, None] = None,
        *,
        _entries: Optional[dict[str, RegistryEntry]] = None,
        _meta: Optional[dict[str, Any]] = None,
    ) -> None:
        """初始化。

        Args:
            path: YAML 文件路径；为 ``None`` 时创建空注册表（仅内存）。
            _entries: 测试用 — 预置 entry 字典（跳过磁盘加载）。
            _meta: 测试用 — 预置顶层元信息。
        """

        self._path: Optional[Path] = Path(path).resolve() if path is not None else None
        self._entries: dict[str, RegistryEntry] = {}
        self._meta: dict[str, Any] = {}
        # 同义改写 diff 候选库（in-memory；key=agent_id, value=list of ParaphraseDiff）。
        # 该存储仅供 M1 paraphrase 反查使用（task 18 recover_prompt_hash_from_diff），
        # 不参与 YAML 持久化；外部模块可通过 register_diff_candidate / iter_diff_candidates
        # 读写。设计上与 RegistryEntry 解耦，避免污染 YAML schema。
        self._diff_candidates: dict[str, list[Any]] = {}

        if _entries is not None:
            # 旁路加载（测试 / 内存构造）
            self._entries = dict(_entries)
            self._meta = dict(_meta) if _meta else {}
            return

        if self._path is not None:
            self.reload_from_disk()

    # ------------------------------------------------------------------
    # 加载 / 持久化
    # ------------------------------------------------------------------

    def reload_from_disk(self) -> int:
        """从磁盘重新加载 YAML。

        Returns:
            加载的条目数。
        """

        if self._path is None:
            raise RegistryFileError("registry 未绑定文件路径，无法 reload_from_disk")
        return self._load_into(self._path)

    def _load_into(self, path: Path) -> int:
        if not path.exists():
            raise RegistryFileError(f"registry 文件不存在：{path}")
        if not path.is_file():
            raise RegistryFileError(f"registry 路径不是文件：{path}")

        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise RegistryFileError(f"registry YAML 解析失败：{exc}") from exc

        return self._ingest_payload(raw)

    def _ingest_payload(self, raw: Any) -> int:
        """将已解析的 YAML dict 灌入内存索引。"""

        if raw is None:
            self._entries.clear()
            self._meta = {}
            return 0
        if not isinstance(raw, dict):
            raise RegistryFieldError(
                f"registry 顶层必须为 dict，实际 {type(raw).__name__}"
            )

        # 顶层元信息
        meta: dict[str, Any] = {}
        for key in META_FIELDS:
            if key in raw:
                meta[key] = raw[key]
        agents_raw = raw.get("agents")
        if agents_raw is None:
            raise RegistryFieldError("registry YAML 缺少 'agents' 列表")

        entries: dict[str, RegistryEntry] = {}
        if not isinstance(agents_raw, list):
            raise RegistryFieldError(
                f"registry 'agents' 必须为 list，实际 {type(agents_raw).__name__}"
            )

        for idx, item in enumerate(agents_raw):
            if not isinstance(item, dict):
                raise RegistryFieldError(
                    f"agents[{idx}] 必须为 dict，实际 {type(item).__name__}"
                )
            for fname in REQUIRED_FIELDS:
                if fname not in item:
                    raise RegistryFieldError(
                        f"agents[{idx}] 缺少必填字段 {fname!r}"
                    )
                if not isinstance(item[fname], str):
                    raise RegistryFieldError(
                        f"agents[{idx}].{fname} 必须为 str，实际 "
                        f"{type(item[fname]).__name__}"
                    )
            kwargs: dict[str, Any] = {}
            for fname in REQUIRED_FIELDS:
                kwargs[fname] = item[fname]
            for fname in OPTIONAL_FIELDS:
                value = item.get(fname, "")
                kwargs[fname] = value if isinstance(value, str) else str(value)

            entry = RegistryEntry(**kwargs)
            if entry.agent_id in entries:
                raise RegistryFieldError(
                    f"registry agent_id 重复：{entry.agent_id!r}"
                )
            entries[entry.agent_id] = entry

        # 全部校验通过再覆盖（避免半成品状态）
        self._entries = entries
        self._meta = meta
        _LOG.info(
            "registry 加载完成：path=%s entries=%d", self._path, len(self._entries)
        )
        return len(self._entries)

    def save_to_disk(self, path: Optional[Union[str, Path]] = None) -> Path:
        """将内存 entry 列表写回 YAML。

        Args:
            path: 目标路径；默认覆盖 ``self._path``。

        Returns:
            实际写入的绝对路径。
        """

        target: Optional[Path]
        if path is None:
            target = self._path
        else:
            target = Path(path).resolve()
        if target is None:
            raise RegistryFileError("save_to_disk 缺少目标路径")

        payload: dict[str, Any] = dict(self._meta)
        payload["agents"] = [entry.to_dict() for entry in self.list()]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            yaml.safe_dump(
                payload,
                allow_unicode=True,
                sort_keys=False,
                default_flow_style=False,
            ),
            encoding="utf-8",
        )
        if self._path is None:
            self._path = target
        _LOG.info("registry 写回：path=%s entries=%d", target, len(self._entries))
        return target

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def register(self, entry: RegistryEntry, *, overwrite: bool = True) -> None:
        """注册 / 覆盖一条 entry。

        Args:
            entry: 待注册项；构造期已完成字段校验。
            overwrite: 当 agent_id 已存在时，True=覆盖（warning），
                False=抛 :class:`RegistryFieldError`。
        """

        if entry.agent_id in self._entries:
            if not overwrite:
                raise RegistryFieldError(
                    f"agent_id 已存在且 overwrite=False：{entry.agent_id!r}"
                )
            _LOG.warning("registry register 覆盖已有 entry：%s", entry.agent_id)
        self._entries[entry.agent_id] = entry

    def lookup(self, agent_id: str) -> RegistryEntry:
        """按 agent_id 查找；未命中抛 :class:`NotRegistered`。"""

        if not isinstance(agent_id, str) or not agent_id:
            raise RegistryFieldError(f"agent_id 必须为非空字符串，实际 {agent_id!r}")
        try:
            return self._entries[agent_id]
        except KeyError as exc:
            raise NotRegistered(f"agent_id 未注册：{agent_id!r}") from exc

    def has(self, agent_id: str) -> bool:
        return agent_id in self._entries

    def list(self) -> list[RegistryEntry]:
        """按 agent_id 字典序返回全部 entry 列表。"""

        return [self._entries[k] for k in sorted(self._entries)]

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[RegistryEntry]:
        return iter(self.list())

    def __contains__(self, agent_id: object) -> bool:
        return isinstance(agent_id, str) and agent_id in self._entries

    # ------------------------------------------------------------------
    # 序列化
    # ------------------------------------------------------------------

    def as_dict(self) -> dict[str, Any]:
        """返回 JSON-safe 字典（顶层 + entries）。"""

        return {
            "registry_version": self._meta.get("registry_version"),
            "generated_at": self._meta.get("generated_at"),
            "generated_by": self._meta.get("generated_by"),
            "agents": [entry.to_dict() for entry in self.list()],
            "count": len(self._entries),
        }

    # ------------------------------------------------------------------
    # diff 候选（供 M1 paraphrase 反查使用；不持久化到 YAML）
    # ------------------------------------------------------------------

    def register_diff_candidate(self, agent_id: str, diff: Any) -> None:
        """注册一个 ``ParaphraseDiff`` 候选到指定 agent（in-memory）。

        Args:
            agent_id: 注册表中的 agent_id（必须已存在）。
            diff: ``ParaphraseDiff`` 实例或其 JSON dict。
        """
        if agent_id not in self._entries:
            raise NotRegistered(
                f"无法为未注册的 agent_id 注册 diff 候选：{agent_id!r}"
            )
        self._diff_candidates.setdefault(agent_id, []).append(diff)

    def clear_diff_candidates(self, agent_id: Optional[str] = None) -> int:
        """清空 diff 候选库。

        Args:
            agent_id: 仅清空该 agent 的候选；``None`` 时清空全部。

        Returns:
            被清除的候选数。
        """
        if agent_id is None:
            total = sum(len(v) for v in self._diff_candidates.values())
            self._diff_candidates.clear()
            return total
        removed = len(self._diff_candidates.get(agent_id, []))
        self._diff_candidates.pop(agent_id, None)
        return removed

    def iter_diff_candidates(self) -> Iterator[tuple[str, str, Any]]:
        """遍历 (agent_id, prompt_hash, diff) 三元组。

        按 agent_id 字典序输出，便于测试稳定断言。
        """
        for agent_id in sorted(self._diff_candidates):
            entry = self._entries.get(agent_id)
            prompt_hash = entry.prompt_hash if entry is not None else ""
            for diff in self._diff_candidates[agent_id]:
                yield (agent_id, prompt_hash, diff)

    def diff_candidate_count(self, agent_id: Optional[str] = None) -> int:
        """返回指定 agent（或全部）的 diff 候选数。"""
        if agent_id is None:
            return sum(len(v) for v in self._diff_candidates.values())
        return len(self._diff_candidates.get(agent_id, []))


__all__ = [
    "META_FIELDS",
    "NotRegistered",
    "OPTIONAL_FIELDS",
    "PromptRegistry",
    "RegistryEntry",
    "RegistryError",
    "RegistryFieldError",
    "RegistryFileError",
    "REQUIRED_FIELDS",
]