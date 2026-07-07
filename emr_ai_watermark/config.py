"""应用配置模块（config.py）。

设计要点
========

* **AppConfig** — 不可变 dataclass，封装运行期所有可配置项：
  - ``private_key_dir`` ：Ed25519 私钥 / 公钥 PEM 落盘目录
  - ``registry_path``   ：prompt/agent 注册表 YAML 路径
  - ``ocr_dpi``         ：OCR 渲染 DPI（300 / 600）
  - ``paraphrase_cache_dir`` ：同义改写模型本地缓存目录
  - ``merkle_db_path``  ：Merkle 根 SQLite 落盘路径
  - ``audit_log_path``  ：JSONL WORM 审计日志路径
  - ``log_dir``         ：运行日志目录
* **加载策略**：
  1. 默认值（兜底）
  2. ``.env`` 文件（按 KEY=VALUE 行解析；不依赖 python-dotenv）
  3. 进程环境变量（``os.environ``，覆盖 .env）
  4. ``overrides`` 字典（最高优先级，便于 CLI 注入）
* **缺失文件 / 解析失败** — 静默使用默认值 + ``logging.warning`` 提示，
  避免阻塞启动；上层模块对真正必填项（registry / private key）做
  ``RegistryError`` / ``Ed25519Error`` 拦截。
* **路径规范化** — 所有目录路径 ``Path.resolve()``，便于跨平台一致性
  与日志可读。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

_LOG = logging.getLogger("emr_ai_watermark.config")

# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class ConfigError(Exception):
    """config 模块通用异常基类。"""


class ConfigEnvError(ConfigError):
    """``.env`` 文件解析失败（行格式不合法 / KEY 含非法字符）。"""


# ---------------------------------------------------------------------------
# 默认值
# ---------------------------------------------------------------------------

# 项目根目录（config.py 所在包上两级 = 项目子目录）
_PROJECT_ROOT = Path(__file__).resolve().parents[1]

_DEFAULTS: dict[str, Any] = {
    "private_key_dir": _PROJECT_ROOT / "priv",
    "registry_path": _PROJECT_ROOT / "data" / "registry.yaml",
    "ocr_dpi": 300,
    "paraphrase_cache_dir": _PROJECT_ROOT / ".cache" / "paraphrase",
    "merkle_db_path": _PROJECT_ROOT / "data" / "merkle" / "roots.sqlite3",
    "audit_log_path": _PROJECT_ROOT / "logs" / "audit.jsonl",
    "log_dir": _PROJECT_ROOT / "logs",
}

# 环境变量名约定（统一前缀 EMR_AI_WM_）
_ENV_PREFIX = "EMR_AI_WM_"

# .env 行格式正则：KEY=VALUE；VALUE 可选配双引号
_ENV_KEY_VALID = __import__("re").compile(r"^[A-Z][A-Z0-9_]*$")


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AppConfig:
    """应用运行配置（不可变）。"""

    private_key_dir: Path = field(default_factory=lambda: _DEFAULTS["private_key_dir"])
    registry_path: Path = field(default_factory=lambda: _DEFAULTS["registry_path"])
    ocr_dpi: int = 300
    paraphrase_cache_dir: Path = field(
        default_factory=lambda: _DEFAULTS["paraphrase_cache_dir"]
    )
    merkle_db_path: Path = field(default_factory=lambda: _DEFAULTS["merkle_db_path"])
    audit_log_path: Path = field(default_factory=lambda: _DEFAULTS["audit_log_path"])
    log_dir: Path = field(default_factory=lambda: _DEFAULTS["log_dir"])

    def as_dict(self) -> dict[str, Any]:
        """返回 JSON-safe 字典（Path → str）。"""

        return {
            "private_key_dir": str(self.private_key_dir),
            "registry_path": str(self.registry_path),
            "ocr_dpi": int(self.ocr_dpi),
            "paraphrase_cache_dir": str(self.paraphrase_cache_dir),
            "merkle_db_path": str(self.merkle_db_path),
            "audit_log_path": str(self.audit_log_path),
            "log_dir": str(self.log_dir),
        }


# ---------------------------------------------------------------------------
# .env 解析
# ---------------------------------------------------------------------------


def parse_env_file(path: Optional[Path]) -> dict[str, str]:
    """解析 ``.env`` 文件，返回 KEY→VALUE 字典。

    规则：
        * 跳过空行与以 ``#`` 开头的注释行；
        * KEY 必须匹配 ``^[A-Z][A-Z0-9_]*$``，否则抛 :class:`ConfigEnvError`；
        * VALUE 可选配双引号 / 单引号，引号内视为字面值；
        * 不存在 / 不可读 → 返回空字典（warning 日志）。

    Args:
        path: ``.env`` 文件绝对路径；为 ``None`` 时直接返回 ``{}``。

    Returns:
        KEY→VALUE 字典。
    """

    if path is None:
        return {}
    p = Path(path)
    if not p.exists():
        _LOG.warning("config: .env 文件不存在 %s，使用默认配置", p)
        return {}
    if not p.is_file():
        _LOG.warning("config: .env 路径不是文件 %s，使用默认配置", p)
        return {}

    out: dict[str, str] = {}
    for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ConfigEnvError(f".env 第 {lineno} 行缺少 '='：{raw!r}")
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if not _ENV_KEY_VALID.match(key):
            raise ConfigEnvError(
                f".env 第 {lineno} 行 KEY 非法 {key!r}（仅允许大写字母/数字/下划线）"
            )
        # 去引号
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        out[key] = value
    return out


def _coerce(raw: str, default: Any) -> Any:
    """将字符串值按 default 的类型转换；失败时回退到 default。"""

    if isinstance(default, bool):
        # 显式 bool 分支（int 分支会先把 "300" 当 True 处理）
        lowered = raw.strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off"):
            return False
        return default
    if isinstance(default, int) and not isinstance(default, bool):
        try:
            return int(raw.strip())
        except (TypeError, ValueError):
            _LOG.warning("config: 无法将 %r 解析为 int，回退到默认 %r", raw, default)
            return default
    if isinstance(default, Path):
        return Path(raw.strip()).expanduser()
    return raw


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


def load_config(
    env_path: Optional[Path] = None,
    overrides: Optional[Mapping[str, Any]] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> AppConfig:
    """加载应用配置。

    优先级（高 → 低）：``overrides`` > ``os.environ`` > ``.env`` > 默认值。

    Args:
        env_path: ``.env`` 文件路径；默认 ``<PROJECT_ROOT>/.env``。
        overrides: 字典形式的强制覆盖（key 同 AppConfig 字段名）。
        environ: 进程环境字典；默认 ``os.environ``。

    Returns:
        :class:`AppConfig` 实例。
    """

    if env_path is None:
        env_path = _PROJECT_ROOT / ".env"

    env_file_map = parse_env_file(env_path)
    env_proc_map = dict(environ if environ is not None else os.environ)

    # 合并三层：env_file < env_proc < overrides
    merged: dict[str, Any] = {}

    def _pick(field_name: str, default: Any) -> Any:
        """按优先级拾取最终值。"""

        env_key = _ENV_PREFIX + field_name.upper()
        if field_name in (overrides or {}):
            return overrides[field_name]
        if env_key in env_proc_map:
            return _coerce(env_proc_map[env_key], default)
        if env_key in env_file_map:
            return _coerce(env_file_map[env_key], default)
        return default

    return AppConfig(
        private_key_dir=Path(_pick("private_key_dir", _DEFAULTS["private_key_dir"])),
        registry_path=Path(_pick("registry_path", _DEFAULTS["registry_path"])),
        ocr_dpi=int(_pick("ocr_dpi", _DEFAULTS["ocr_dpi"])),
        paraphrase_cache_dir=Path(
            _pick("paraphrase_cache_dir", _DEFAULTS["paraphrase_cache_dir"])
        ),
        merkle_db_path=Path(_pick("merkle_db_path", _DEFAULTS["merkle_db_path"])),
        audit_log_path=Path(_pick("audit_log_path", _DEFAULTS["audit_log_path"])),
        log_dir=Path(_pick("log_dir", _DEFAULTS["log_dir"])),
    )


def iter_env_keys() -> Iterable[str]:
    """列出所有可识别环境变量名（仅展示用）。"""

    for field_name in AppConfig.__dataclass_fields__:  # type: ignore[attr-defined]
        yield _ENV_PREFIX + field_name.upper()


__all__ = [
    "AppConfig",
    "ConfigError",
    "ConfigEnvError",
    "iter_env_keys",
    "load_config",
    "parse_env_file",
]