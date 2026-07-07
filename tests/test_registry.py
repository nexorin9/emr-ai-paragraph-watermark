"""PromptRegistry / AppConfig / parse_env_file 单元测试。

覆盖：
* register / lookup / list / reload_from_disk 增删改查路径
* agent_id 不存在 → NotRegistered
* 字段缺失 / 类型异常 / prompt_hash 长度非法 / training_cutoff_month 格式异常
* YAML 顶层缺失 'agents' / 非 list / agent_id 重复
* load_config 四层优先级（defaults < .env < env < overrides）
* parse_env_file 注释 / 引号 / 非法 KEY / 缺失文件 / 路径不是文件
"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest
import yaml

from emr_ai_watermark.config import (
    AppConfig,
    ConfigEnvError,
    load_config,
    parse_env_file,
)
from emr_ai_watermark.registry import (
    NotRegistered,
    PromptRegistry,
    RegistryEntry,
    RegistryFieldError,
    RegistryFileError,
)

from tests.fixtures import data_path

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


# 5 个 agent 占位 hash（64 字符小写 hex，对齐 data/registry.yaml 实际值）
HASH_RUG = "9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e"
HASH_ABX = "1a2b3c4d5e6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e8f"
HASH_NUR = "5e6f7081928374a5b6c7d8e9f0a1b2c3d4e5f6071829a4b5c6d7e8f9a0b1c2d3"
HASH_DSG = "c3d4e5f60718293a4b5c6d7e8f9a0b1c2d3e4f5061728a4b5c6d7e8f9a0b1c2d"
HASH_QA = "a4b5c6d7e8f9a0b1c2d3e4f5061728a4b5c6d7e8f9a0b1c2d3e4f5061728a4b5"


def _make_entry(
    agent_id: str = "agent-x-v1.0",
    role: str = "测试角色",
    department: str = "信息科",
    prompt_version: str = "1.0.0",
    prompt_hash: str = HASH_RUG,
    training_cutoff_month: str = "2026-04",
    model_family: str = "internal-qc-llm",
    notes: str = "test entry",
) -> RegistryEntry:
    return RegistryEntry(
        agent_id=agent_id,
        role=role,
        department=department,
        prompt_version=prompt_version,
        prompt_hash=prompt_hash,
        training_cutoff_month=training_cutoff_month,
        model_family=model_family,
        notes=notes,
    )


@pytest.fixture
def empty_registry() -> PromptRegistry:
    """无路径、纯内存的注册表。"""

    return PromptRegistry(path=None)


@pytest.fixture
def tmp_yaml(tmp_path: Path) -> Path:
    """写一份临时 YAML 注册表（含 2 个 entry）。"""

    payload = {
        "registry_version": 1,
        "generated_at": "2026-07-07T00:00:00Z",
        "agents": [
            {
                "agent_id": "agent-a-v1.0",
                "role": "角色 A",
                "department": "信息科",
                "prompt_version": "1.0.0",
                "prompt_hash": HASH_RUG,
                "training_cutoff_month": "2026-04",
                "model_family": "internal-qc-llm",
                "notes": "A",
            },
            {
                "agent_id": "agent-b-v0.1",
                "role": "角色 B",
                "department": "质控科",
                "prompt_version": "0.1.2",
                "prompt_hash": HASH_ABX,
                "training_cutoff_month": "2026-03",
                "model_family": "internal-qc-llm",
                "notes": "B",
            },
        ],
    }
    p = tmp_path / "registry.yaml"
    p.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return p


# ---------------------------------------------------------------------------
# RegistryEntry 字段校验
# ---------------------------------------------------------------------------


class TestRegistryEntryFieldValidation:
    def test_minimal_entry_ok(self) -> None:
        entry = _make_entry()
        assert entry.agent_id == "agent-x-v1.0"
        assert entry.prompt_hash == HASH_RUG

    def test_short_prompt_hash_raises(self) -> None:
        with pytest.raises(RegistryFieldError, match="prompt_hash"):
            RegistryEntry(
                agent_id="x",
                role="r",
                department="d",
                prompt_version="1.0.0",
                prompt_hash="abcd",
                training_cutoff_month="2026-04",
            )

    def test_uppercase_prompt_hash_raises(self) -> None:
        with pytest.raises(RegistryFieldError, match="prompt_hash"):
            RegistryEntry(
                agent_id="x",
                role="r",
                department="d",
                prompt_version="1.0.0",
                prompt_hash=HASH_RUG.upper(),
                training_cutoff_month="2026-04",
            )

    def test_non_hex_prompt_hash_raises(self) -> None:
        bad = "z" * 64
        with pytest.raises(RegistryFieldError, match="prompt_hash"):
            RegistryEntry(
                agent_id="x",
                role="r",
                department="d",
                prompt_version="1.0.0",
                prompt_hash=bad,
                training_cutoff_month="2026-04",
            )

    def test_bad_cutoff_month_raises(self) -> None:
        with pytest.raises(RegistryFieldError, match="training_cutoff_month"):
            RegistryEntry(
                agent_id="x",
                role="r",
                department="d",
                prompt_version="1.0.0",
                prompt_hash=HASH_RUG,
                training_cutoff_month="2026-13",
            )

    def test_short_cutoff_month_raises(self) -> None:
        with pytest.raises(RegistryFieldError, match="training_cutoff_month"):
            RegistryEntry(
                agent_id="x",
                role="r",
                department="d",
                prompt_version="1.0.0",
                prompt_hash=HASH_RUG,
                training_cutoff_month="2026-4",
            )

    def test_empty_required_field_raises(self) -> None:
        with pytest.raises(RegistryFieldError):
            RegistryEntry(
                agent_id="x",
                role="",
                department="d",
                prompt_version="1.0.0",
                prompt_hash=HASH_RUG,
                training_cutoff_month="2026-04",
            )

    def test_to_dict_round_trip(self) -> None:
        entry = _make_entry()
        d = entry.to_dict()
        assert d["agent_id"] == entry.agent_id
        assert d["prompt_hash"] == entry.prompt_hash
        # 重建：传入全部字段（frozen=True → 不允许修改）
        rebuilt = RegistryEntry(**d)
        assert rebuilt == entry

    def test_frozen_blocks_mutation(self) -> None:
        entry = _make_entry()
        with pytest.raises(Exception):
            entry.agent_id = "mutated"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# PromptRegistry CRUD
# ---------------------------------------------------------------------------


class TestPromptRegistryCRUD:
    def test_load_from_yaml(self, tmp_yaml: Path) -> None:
        reg = PromptRegistry(path=tmp_yaml)
        assert len(reg) == 2
        assert "agent-a-v1.0" in reg
        assert "agent-b-v0.1" in reg

    def test_load_default_registry_yaml(self) -> None:
        """data/registry.yaml 种子文件可被加载（task 2 落盘）。"""

        reg = PromptRegistry(path=data_path("registry.yaml"))
        assert len(reg) == 5
        e = reg.lookup("agent-rug-check-v1.7")
        assert e.role == "合理用药审查"
        assert e.prompt_hash == HASH_RUG

    def test_lookup_missing_raises_not_registered(self, tmp_yaml: Path) -> None:
        reg = PromptRegistry(path=tmp_yaml)
        with pytest.raises(NotRegistered, match="agent-ghost"):
            reg.lookup("agent-ghost")

    def test_lookup_empty_raises_field_error(self, tmp_yaml: Path) -> None:
        reg = PromptRegistry(path=tmp_yaml)
        with pytest.raises(RegistryFieldError):
            reg.lookup("")

    def test_lookup_non_string_raises_field_error(self, tmp_yaml: Path) -> None:
        reg = PromptRegistry(path=tmp_yaml)
        with pytest.raises(RegistryFieldError):
            reg.lookup(123)  # type: ignore[arg-type]

    def test_list_sorted_by_agent_id(self, tmp_yaml: Path) -> None:
        reg = PromptRegistry(path=tmp_yaml)
        ids = [e.agent_id for e in reg.list()]
        assert ids == sorted(ids)

    def test_has_returns_bool(self, tmp_yaml: Path) -> None:
        reg = PromptRegistry(path=tmp_yaml)
        assert reg.has("agent-a-v1.0") is True
        assert reg.has("ghost") is False

    def test_contains_dunder(self, tmp_yaml: Path) -> None:
        reg = PromptRegistry(path=tmp_yaml)
        assert "agent-a-v1.0" in reg
        assert "ghost" not in reg

    def test_iter_yields_sorted(self, tmp_yaml: Path) -> None:
        reg = PromptRegistry(path=tmp_yaml)
        ids = [e.agent_id for e in iter(reg)]
        assert ids == sorted(ids)

    def test_register_new_entry(self, empty_registry: PromptRegistry) -> None:
        e = _make_entry(agent_id="agent-new-v1.0")
        empty_registry.register(e)
        assert empty_registry.has("agent-new-v1.0")
        assert empty_registry.lookup("agent-new-v1.0") == e

    def test_register_overwrite_warns(self, tmp_yaml: Path) -> None:
        reg = PromptRegistry(path=tmp_yaml)
        new_entry = _make_entry(
            agent_id="agent-a-v1.0",
            prompt_hash=HASH_ABX,  # 修改 hash
            notes="overwritten",
        )
        reg.register(new_entry)  # 默认 overwrite=True
        assert reg.lookup("agent-a-v1.0").prompt_hash == HASH_ABX
        assert reg.lookup("agent-a-v1.0").notes == "overwritten"

    def test_register_overwrite_false_raises(self, tmp_yaml: Path) -> None:
        reg = PromptRegistry(path=tmp_yaml)
        new_entry = _make_entry(agent_id="agent-a-v1.0")
        with pytest.raises(RegistryFieldError, match="overwrite=False"):
            reg.register(new_entry, overwrite=False)

    def test_len_and_iter(self, tmp_yaml: Path) -> None:
        reg = PromptRegistry(path=tmp_yaml)
        assert len(reg) == 2
        assert sum(1 for _ in reg) == 2


# ---------------------------------------------------------------------------
# reload_from_disk / save_to_disk
# ---------------------------------------------------------------------------


class TestRegistryReload:
    def test_reload_picks_up_disk_changes(self, tmp_yaml: Path) -> None:
        reg = PromptRegistry(path=tmp_yaml)
        assert len(reg) == 2

        # 在磁盘上追加一个 agent
        payload = yaml.safe_load(tmp_yaml.read_text(encoding="utf-8"))
        payload["agents"].append(
            {
                "agent_id": "agent-c-v2.0",
                "role": "角色 C",
                "department": "护理部",
                "prompt_version": "2.0.0",
                "prompt_hash": HASH_NUR,
                "training_cutoff_month": "2026-05",
                "model_family": "internal-qc-llm",
                "notes": "C",
            }
        )
        tmp_yaml.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

        n = reg.reload_from_disk()
        assert n == 3
        assert "agent-c-v2.0" in reg

    def test_reload_no_path_raises(self, empty_registry: PromptRegistry) -> None:
        with pytest.raises(RegistryFileError):
            empty_registry.reload_from_disk()

    def test_save_round_trip(self, tmp_yaml: Path, tmp_path: Path) -> None:
        reg = PromptRegistry(path=tmp_yaml)
        out = tmp_path / "out.yaml"
        written = reg.save_to_disk(path=out)
        assert written == out
        assert out.exists()

        reg2 = PromptRegistry(path=out)
        assert len(reg2) == 2
        assert reg2.lookup("agent-a-v1.0").prompt_hash == HASH_RUG

    def test_save_overwrite_original(self, tmp_yaml: Path) -> None:
        reg = PromptRegistry(path=tmp_yaml)
        reg.register(_make_entry(agent_id="agent-extra-v9.9", prompt_hash=HASH_QA))
        reg.save_to_disk()  # 不传 path → 写回 self._path
        reg2 = PromptRegistry(path=tmp_yaml)
        assert len(reg2) == 3
        assert "agent-extra-v9.9" in reg2

    def test_save_no_path_raises(self, empty_registry: PromptRegistry) -> None:
        with pytest.raises(RegistryFileError):
            empty_registry.save_to_disk()


# ---------------------------------------------------------------------------
# YAML 字段缺失 / 格式异常
# ---------------------------------------------------------------------------


class TestRegistryFieldErrors:
    def test_missing_required_field_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text(
            textwrap.dedent(
                f"""
                agents:
                  - agent_id: agent-x
                    role: r
                    department: d
                    prompt_version: 1.0.0
                    prompt_hash: {HASH_RUG}
                    # 缺 training_cutoff_month
                """
            ).strip(),
            encoding="utf-8",
        )
        with pytest.raises(RegistryFieldError, match="training_cutoff_month"):
            PromptRegistry(path=p)

    def test_wrong_type_for_field_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text(
            textwrap.dedent(
                f"""
                agents:
                  - agent_id: agent-x
                    role: r
                    department: d
                    prompt_version: 1.0.0
                    prompt_hash: {HASH_RUG}
                    training_cutoff_month: 202604
                """
            ).strip(),
            encoding="utf-8",
        )
        with pytest.raises(RegistryFieldError):
            PromptRegistry(path=p)

    def test_bad_prompt_hash_format_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text(
            textwrap.dedent(
                """
                agents:
                  - agent_id: agent-x
                    role: r
                    department: d
                    prompt_version: 1.0.0
                    prompt_hash: deadbeef
                    training_cutoff_month: "2026-04"
                """
            ).strip(),
            encoding="utf-8",
        )
        with pytest.raises(RegistryFieldError, match="prompt_hash"):
            PromptRegistry(path=p)

    def test_duplicate_agent_id_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text(
            textwrap.dedent(
                f"""
                agents:
                  - agent_id: dup
                    role: r
                    department: d
                    prompt_version: 1.0.0
                    prompt_hash: {HASH_RUG}
                    training_cutoff_month: "2026-04"
                  - agent_id: dup
                    role: r2
                    department: d2
                    prompt_version: 1.0.0
                    prompt_hash: {HASH_ABX}
                    training_cutoff_month: "2026-04"
                """
            ).strip(),
            encoding="utf-8",
        )
        with pytest.raises(RegistryFieldError, match="重复"):
            PromptRegistry(path=p)

    def test_missing_agents_key_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text(
            "registry_version: 1\n",
            encoding="utf-8",
        )
        with pytest.raises(RegistryFieldError, match="agents"):
            PromptRegistry(path=p)

    def test_agents_not_list_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text(
            "agents: notalist\n",
            encoding="utf-8",
        )
        with pytest.raises(RegistryFieldError):
            PromptRegistry(path=p)

    def test_yaml_parse_error_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text("agents: [unclosed\n", encoding="utf-8")
        with pytest.raises(RegistryFileError):
            PromptRegistry(path=p)

    def test_nonexistent_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(RegistryFileError):
            PromptRegistry(path=tmp_path / "missing.yaml")

    def test_path_is_directory_raises(self, tmp_path: Path) -> None:
        with pytest.raises(RegistryFileError):
            PromptRegistry(path=tmp_path)


# ---------------------------------------------------------------------------
# as_dict 序列化
# ---------------------------------------------------------------------------


class TestRegistrySerialization:
    def test_as_dict_shape(self, tmp_yaml: Path) -> None:
        reg = PromptRegistry(path=tmp_yaml)
        d = reg.as_dict()
        assert d["count"] == 2
        assert d["registry_version"] == 1
        assert len(d["agents"]) == 2
        agent_ids = {a["agent_id"] for a in d["agents"]}
        assert agent_ids == {"agent-a-v1.0", "agent-b-v0.1"}


# ---------------------------------------------------------------------------
# parse_env_file
# ---------------------------------------------------------------------------


class TestParseEnvFile:
    def test_none_returns_empty(self) -> None:
        assert parse_env_file(None) == {}

    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        assert parse_env_file(tmp_path / "missing.env") == {}

    def test_basic_key_value(self, tmp_path: Path) -> None:
        p = tmp_path / ".env"
        p.write_text("FOO=bar\nBAZ=qux\n", encoding="utf-8")
        out = parse_env_file(p)
        assert out == {"FOO": "bar", "BAZ": "qux"}

    def test_comment_lines_skipped(self, tmp_path: Path) -> None:
        p = tmp_path / ".env"
        p.write_text("# comment\nFOO=bar\n# another\n", encoding="utf-8")
        out = parse_env_file(p)
        assert out == {"FOO": "bar"}

    def test_blank_lines_skipped(self, tmp_path: Path) -> None:
        p = tmp_path / ".env"
        p.write_text("\n\nFOO=bar\n\n", encoding="utf-8")
        out = parse_env_file(p)
        assert out == {"FOO": "bar"}

    def test_double_quoted_value(self, tmp_path: Path) -> None:
        p = tmp_path / ".env"
        p.write_text('FOO="hello world"\n', encoding="utf-8")
        out = parse_env_file(p)
        assert out == {"FOO": "hello world"}

    def test_single_quoted_value(self, tmp_path: Path) -> None:
        p = tmp_path / ".env"
        p.write_text("FOO='hello world'\n", encoding="utf-8")
        out = parse_env_file(p)
        assert out == {"FOO": "hello world"}

    def test_invalid_key_raises(self, tmp_path: Path) -> None:
        p = tmp_path / ".env"
        p.write_text("lowercase=val\n", encoding="utf-8")
        with pytest.raises(ConfigEnvError, match="KEY 非法"):
            parse_env_file(p)

    def test_missing_equals_raises(self, tmp_path: Path) -> None:
        p = tmp_path / ".env"
        p.write_text("FOOBAR\n", encoding="utf-8")
        with pytest.raises(ConfigEnvError, match="缺少"):
            parse_env_file(p)

    def test_path_not_file_returns_empty(self, tmp_path: Path) -> None:
        assert parse_env_file(tmp_path) == {}


# ---------------------------------------------------------------------------
# load_config 四层优先级
# ---------------------------------------------------------------------------


class TestLoadConfig:
    def test_defaults_when_no_env_or_overrides(self, tmp_path: Path) -> None:
        # 显式提供不存在的 .env 路径
        cfg = load_config(
            env_path=tmp_path / "missing.env",
            overrides=None,
            environ={},
        )
        assert isinstance(cfg, AppConfig)
        # 默认 ocr_dpi=300
        assert cfg.ocr_dpi == 300
        # 默认路径包含 project 子目录
        assert cfg.registry_path.name == "registry.yaml"
        assert cfg.private_key_dir.name == "priv"

    def test_overrides_take_priority(self, tmp_path: Path) -> None:
        cfg = load_config(
            env_path=tmp_path / "missing.env",
            overrides={"ocr_dpi": 600},
            environ={},
        )
        assert cfg.ocr_dpi == 600

    def test_environ_overrides_defaults(self, tmp_path: Path) -> None:
        cfg = load_config(
            env_path=tmp_path / "missing.env",
            overrides=None,
            environ={"EMR_AI_WM_OCR_DPI": "600"},
        )
        assert cfg.ocr_dpi == 600

    def test_overrides_beats_environ(self, tmp_path: Path) -> None:
        cfg = load_config(
            env_path=tmp_path / "missing.env",
            overrides={"ocr_dpi": 600},
            environ={"EMR_AI_WM_OCR_DPI": "300"},
        )
        assert cfg.ocr_dpi == 600

    def test_env_file_loaded(self, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "EMR_AI_WM_OCR_DPI=600\nEMR_AI_WM_LOG_DIR=/tmp/logs\n",
            encoding="utf-8",
        )
        cfg = load_config(
            env_path=env_file,
            overrides=None,
            environ={},
        )
        assert cfg.ocr_dpi == 600
        assert str(cfg.log_dir).endswith("logs")

    def test_env_file_beats_defaults_but_loses_to_environ(
        self, tmp_path: Path
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("EMR_AI_WM_OCR_DPI=600\n", encoding="utf-8")
        cfg = load_config(
            env_path=env_file,
            overrides=None,
            environ={"EMR_AI_WM_OCR_DPI": "1200"},
        )
        assert cfg.ocr_dpi == 1200

    def test_int_coercion_failure_keeps_default(self, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("EMR_AI_WM_OCR_DPI=notanint\n", encoding="utf-8")
        cfg = load_config(env_path=env_file, environ={})
        assert cfg.ocr_dpi == 300  # 回退到默认

    def test_path_fields_parsed(self, tmp_path: Path) -> None:
        cfg = load_config(
            env_path=tmp_path / "missing.env",
            overrides={"private_key_dir": tmp_path / "k"},
            environ={},
        )
        assert cfg.private_key_dir == tmp_path / "k"

    def test_as_dict_returns_string_paths(self, tmp_path: Path) -> None:
        cfg = load_config(
            env_path=tmp_path / "missing.env",
            overrides=None,
            environ={},
        )
        d = cfg.as_dict()
        assert isinstance(d["private_key_dir"], str)
        assert isinstance(d["registry_path"], str)
        assert isinstance(d["ocr_dpi"], int)

    def test_frozen_blocks_mutation(self, tmp_path: Path) -> None:
        cfg = load_config(env_path=tmp_path / "missing.env", environ={})
        with pytest.raises(Exception):
            cfg.ocr_dpi = 600  # type: ignore[misc]

    def test_iter_env_keys(self) -> None:
        from emr_ai_watermark.config import iter_env_keys
        keys = list(iter_env_keys())
        assert "EMR_AI_WM_PRIVATE_KEY_DIR" in keys
        assert "EMR_AI_WM_REGISTRY_PATH" in keys
        assert "EMR_AI_WM_OCR_DPI" in keys
        assert "EMR_AI_WM_AUDIT_LOG_PATH" in keys