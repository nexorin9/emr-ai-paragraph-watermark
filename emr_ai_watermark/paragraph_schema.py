"""M8 · 段落元数据 schema + FHIR bridge（paragraph_schema.py）。

本模块为 **段落元数据** 提供：

1. **统一数据契约**：``ParagraphMeta``（段落输入元数据，``frozen=True``）
   与 ``EmbeddedParagraph``（嵌入后输出结构）的 **重新导出**，让调用方
   只 ``from emr_ai_watermark.paragraph_schema import ...`` 即可使用 ——
   数据契约真相源仍在 ``embed.py``，本模块不复制 dataclass 定义，避免双
   份定义导致不一致。

2. **FHIR extension 桥接**：把 ``ParagraphMeta`` 序列化为独立的「段落元
   数据」FHIR extension 字典列表（``meta_to_fhir_extension``），并从同
   构 extension 列表反查回 ``ParagraphMeta``（``meta_from_fhir_extension``）。

3. **职责边界（与 M3 ``fhir_adapter.py`` 严格正交）**：

   * ``fhir_adapter.py`` 负责 **5 个 AI 水印扩展**（namespace =
     ``https://example.org/fhir/ai-watermark``），含 zwc payload / paraph-
     rase diff / signature / agent_id / prompt_hash；
   * ``paragraph_schema.py`` 负责 **7 个段落元数据扩展**（namespace =
     ``https://example.org/fhir/paragraph-meta``），含 paragraph_id /
     text / agent_id / prompt_hash / hospital_id / created_at / signing_key_ref。

   两个命名空间互不冲突，可在同一个 FHIR ``DocumentReference.extension``
   上共存；下游消费端可以只消费其一。

4. **错误体系**：``SchemaError`` 基类 + ``SchemaFieldError``（必填字段
   缺失 / 类型错误 / 格式非法）+ ``SchemaFrozenViolationError``（运行时
   试图修改 frozen 字段）。
"""

from __future__ import annotations

import logging
import re
from typing import Iterable

# 重导出 — 数据契约真相源仍在 embed.py；这里只提供统一入口便于调用方
from .embed import (  # noqa: F401  - 公开 API
    EmbeddedParagraph,
    FallbackPath,
    ParagraphMeta,
    embedded_to_dict,
    make_demo_meta,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 命名空间 / 扩展字段定义
# ---------------------------------------------------------------------------


FHIR_PARAGRAPH_META_NAMESPACE = "https://example.org/fhir/paragraph-meta"

# 7 个段落元数据扩展字段（按 spec.md §3.2 顺序，固定映射）
EXT_PARAGRAPH_ID = f"{FHIR_PARAGRAPH_META_NAMESPACE}#paragraph-id"
EXT_TEXT = f"{FHIR_PARAGRAPH_META_NAMESPACE}#text"
EXT_AGENT_ID = f"{FHIR_PARAGRAPH_META_NAMESPACE}#agent-id"
EXT_PROMPT_HASH = f"{FHIR_PARAGRAPH_META_NAMESPACE}#prompt-hash"
EXT_HOSPITAL_ID = f"{FHIR_PARAGRAPH_META_NAMESPACE}#hospital-id"
EXT_CREATED_AT = f"{FHIR_PARAGRAPH_META_NAMESPACE}#created-at"
EXT_SIGNING_KEY_REF = f"{FHIR_PARAGRAPH_META_NAMESPACE}#signing-key-ref"

# 字段全集（namespace / 必备性校验 / 反查反序列化用）
EXPECTED_META_EXTENSION_URLS: tuple[str, ...] = (
    EXT_PARAGRAPH_ID,
    EXT_TEXT,
    EXT_AGENT_ID,
    EXT_PROMPT_HASH,
    EXT_HOSPITAL_ID,
    EXT_CREATED_AT,
    EXT_SIGNING_KEY_REF,
)


# 必填字段（无默认值的 6 个；signing_key_ref 默认空串，非必填）；
# 字段名采用与 FHIR extension URL 一致的 kebab-case 形式，便于与
# ``_extract_meta_values`` 输出 keys 直接比对。
REQUIRED_META_FIELDS: tuple[str, ...] = (
    "paragraph-id",
    "text",
    "agent-id",
    "prompt-hash",
    "hospital-id",
    "created-at",
)


_PROMPT_HASH_RE = re.compile(r"^[0-9a-fA-F]{64}$")


# ---------------------------------------------------------------------------
# 异常体系
# ---------------------------------------------------------------------------


class SchemaError(Exception):
    """``paragraph_schema`` 模块异常基类。"""


class SchemaFieldError(SchemaError):
    """必填字段缺失、类型错误或格式非法时抛出。"""


class SchemaFrozenViolationError(SchemaError):
    """运行时试图修改 frozen ``ParagraphMeta`` 字段时抛出。"""


# ---------------------------------------------------------------------------
# 内部辅助
# ---------------------------------------------------------------------------


def _ext_value_for_meta(meta: ParagraphMeta) -> dict[str, str]:
    """把 ``ParagraphMeta`` 拍平成 ``{kebab_field: value_str}`` 字典。

    * key 用 kebab-case（与 EXT_* URL 字段名严格一致）；
    * 所有 ``value`` 转 ``str``（FHIR ``valueString`` 仅支持字符串）；
    * ``prompt_hash`` 校验 64 hex 字符 — 非法抛 ``SchemaFieldError``。
    """
    if not meta.prompt_hash or not _PROMPT_HASH_RE.match(meta.prompt_hash):
        raise SchemaFieldError(
            f"prompt_hash 必须为 64 字符 hex，实际 {meta.prompt_hash!r}"
        )
    if not meta.text or not meta.text.strip():
        raise SchemaFieldError("text 必须为非空字符串")
    return {
        "paragraph-id": str(meta.paragraph_id),
        "text": str(meta.text),
        "agent-id": str(meta.agent_id),
        "prompt-hash": str(meta.prompt_hash).lower(),
        "hospital-id": str(meta.hospital_id),
        "created-at": str(meta.created_at),
        "signing-key-ref": str(meta.signing_key_ref or ""),
    }


def _ext_to_url(name: str) -> str:
    """字段名 → FHIR extension URL。"""
    return f"{FHIR_PARAGRAPH_META_NAMESPACE}#{name}"


def _ext_url_to_field_name(url: str) -> str | None:
    """FHIR extension URL → 字段名（仅接受 paragraph-meta 命名空间）。"""
    prefix = f"{FHIR_PARAGRAPH_META_NAMESPACE}#"
    if url.startswith(prefix):
        return url[len(prefix):]
    return None


def _ext_value_string(ext: dict) -> str | None:
    """从 dict-form extension 中读取 ``valueString``，缺失返回 ``None``。"""
    if not isinstance(ext, dict):
        return None
    value = ext.get("valueString")
    return None if value is None else str(value)


# ---------------------------------------------------------------------------
# 公开 API：meta_to_fhir_extension
# ---------------------------------------------------------------------------


def meta_to_fhir_extension(meta: ParagraphMeta) -> list[dict]:
    """把 ``ParagraphMeta`` 序列化为 FHIR R4 extension 字典列表。

    Args:
        meta: 输入段落元数据（``frozen=True`` dataclass）。

    Returns:
        ``list[dict]`` —— 7 个 FHIR ``Extension`` 字典，每个形如
        ``{"url": "<namespace>#<field>", "valueString": "<value>"}``。
        该列表**可直接挂在** ``DocumentReference.extension`` 字段。

    Raises:
        SchemaFieldError: meta 字段缺失 / 格式非法（如 ``prompt_hash`` 非
            64 字符 hex）。

    Notes:
        * 输出顺序固定为 ``EXPECTED_META_EXTENSION_URLS``（dict 视角无序，
          但实际 ``list[dict]`` 保持顺序，便于审计 / diff）；
        * **空字符串字段仍然写入**（与 fhir_adapter 的「缺字段不写」行为
          不同 —— 段落元数据视所有字段为「即使为空也要能读出来」的薄元数
          据，便于 mock EMR 与 audit 联调）。
    """
    values = _ext_value_for_meta(meta)
    extensions: list[dict] = []
    for url in EXPECTED_META_EXTENSION_URLS:
        field_name = url.split("#", 1)[1]
        extensions.append(
            {"url": url, "valueString": values[field_name]}
        )
    return extensions


# ---------------------------------------------------------------------------
# 公开 API：meta_from_fhir_extension
# ---------------------------------------------------------------------------


def _extract_meta_values(extensions: Iterable[dict]) -> dict[str, str]:
    """从扩展列表反序列化字段值；仅接受 paragraph-meta 命名空间。"""
    found: dict[str, str] = {}
    for ext in extensions:
        if not isinstance(ext, dict):
            continue
        url = str(ext.get("url", ""))
        field_name = _ext_url_to_field_name(url)
        if field_name is None:
            continue  # 非本命名空间 — 跳过（不抛错，与 fhir_adapter 相反）
        value = _ext_value_string(ext)
        # None / 空字符串都保留为 "" —— 由 SchemaFieldError 统一校验必填
        found[field_name] = "" if value is None else value

    # 必填字段缺失检查
    missing = [f for f in REQUIRED_META_FIELDS if f not in found]
    if missing:
        raise SchemaFieldError(
            f"必填字段缺失: {missing}; 仅收到 {sorted(found.keys())}"
        )
    # 完整输出顺序（必填 + signing-key-ref）—— 全部为 kebab-case
    ordered_keys = REQUIRED_META_FIELDS + ("signing-key-ref",)
    return {k: found.get(k, "") for k in ordered_keys}


def meta_from_fhir_extension(extensions: Iterable[dict]) -> ParagraphMeta:
    """从 FHIR extension 列表反序列化回 ``ParagraphMeta``。

    Args:
        extensions: FHIR extension dict 列表（可含其他命名空间字段，会被
            自动跳过）。

    Returns:
        重建的 ``ParagraphMeta`` 实例（frozen）。

    Raises:
        SchemaFieldError: 6 个必填字段缺失其中之一、``prompt_hash`` 非 64 字
            符 hex、或 ``text`` 为空。
    """
    if extensions is None:
        extensions = []
    values = _extract_meta_values(extensions)

    prompt_hash = values["prompt-hash"]
    if not _PROMPT_HASH_RE.match(prompt_hash):
        raise SchemaFieldError(
            f"prompt_hash 必须为 64 字符 hex，实际 {prompt_hash!r}"
        )
    text = values["text"]
    if not text or not text.strip():
        raise SchemaFieldError(
            f"text 必须为非空字符串，实际 {text!r}"
        )

    return ParagraphMeta(
        paragraph_id=values["paragraph-id"],
        text=text,
        agent_id=values["agent-id"],
        prompt_hash=prompt_hash,
        hospital_id=values["hospital-id"],
        created_at=values["created-at"],
        signing_key_ref=values.get("signing-key-ref", ""),
    )


# ---------------------------------------------------------------------------
# 公开 API：frozen 守护
# ---------------------------------------------------------------------------


def ensure_frozen_or_raise(meta: ParagraphMeta) -> None:
    """校验 ``meta`` 是 **frozen dataclass** —— 不是则抛 ``SchemaFrozenViolationError``。

    实现策略：纯静态检查 ``dataclasses.is_dataclass`` + ``__dataclass_params__.frozen``
    ，**不**对实例做副作用写操作；显式契约「frozen 不可变对象」必须通过类型
    级别守护，与运行时 setattr 探测无关。

    设计原因：
        * 运行时 setattr 探测易受 ``object.__setattr__`` 影响而绕过；
        * 若调用方传入普通 dataclass / NamedTuple / 普通类实例，业务层可能
          因误用 mutable 对象造成「段落元数据被后续流程修改」的脏数据 bug。
    """
    import dataclasses

    if not dataclasses.is_dataclass(meta):
        raise SchemaFrozenViolationError(
            f"{type(meta).__name__} 不是 dataclass 实例，禁止当作 ParagraphMeta 使用"
        )
    params = getattr(type(meta), "__dataclass_params__", None)
    if params is None or not getattr(params, "frozen", False):
        raise SchemaFrozenViolationError(
            f"{type(meta).__name__} 未声明 frozen=True；"
            "ParagraphMeta 必须为不可变对象以保护审计链完整性"
        )


# ---------------------------------------------------------------------------
# 公共 API：与 fhir_adapter / mock EMR 协同辅助
# ---------------------------------------------------------------------------


def build_combined_extension(
    meta: ParagraphMeta,
    embedded: EmbeddedParagraph | None = None,
) -> list[dict]:
    """生成「段落元数据 + AI 水印」合并扩展列表（一次性挂到 mock EMR）。

    Args:
        meta: 段落元数据（必填）。
        embedded: 已嵌入段落（可选）。为 None 时仅含 7 个段落元数据扩展；
            否则合并 ``fhir_adapter.to_fhir_document_reference`` 的 5 个
            AI 水印扩展（自动避免 namespace 冲突）。

    Returns:
        合并后的 FHIR extension dict 列表，可直接挂在 ``DocumentReference.extension``。
    """
    out = meta_to_fhir_extension(meta)
    if embedded is not None:
        # 延迟导入避免循环（fhir_adapter 依赖 embed，embed 不依赖 fhir_adapter）
        from .fhir_adapter import to_fhir_document_reference

        doc = to_fhir_document_reference(embedded)
        for ext in doc.get("extension", []) or []:
            # fhir_adapter 返回的是 pydantic Extension dict
            url = str(getattr(ext, "url", ext.get("url") if isinstance(ext, dict) else ""))
            value = str(
                getattr(ext, "valueString", ext.get("valueString") if isinstance(ext, dict) else "")
            )
            if not url or not value:
                continue
            out.append({"url": url, "valueString": value})
    return out


# ---------------------------------------------------------------------------
# 反拟真纪律常量化（便于测试 & 调用方复用）
# ---------------------------------------------------------------------------


NO_PLACEHOLDER_HINTS: tuple[str, ...] = (
    # 反拟真提示：典型「真实风格」前缀 — 调用方构造测试数据时应避免混入
    "BATCH-",
    "LOT-",
    "EXP-",
    "ID-",
)


def assert_placeholder_safe(meta: ParagraphMeta, *, max_real_chars: int = 6) -> None:
    """软断言：``meta`` 不混入「真实风格」批次号 / 效期 / 长串 ID 组合。

    Raises:
        SchemaFieldError: 当 ``hospital_id`` / ``paragraph_id`` / ``text`` 中
            检测到可疑「真实风格」前缀或超长连续数字时抛出，便于 CI 阶段
            标记异常测试数据。
    """
    fields_to_check = {
        "hospital_id": meta.hospital_id,
        "paragraph_id": meta.paragraph_id,
        "agent_id": meta.agent_id,
    }
    for name, value in fields_to_check.items():
        if not value:
            continue
        upper = value.upper()
        for hint in NO_PLACEHOLDER_HINTS:
            if hint in upper:
                raise SchemaFieldError(
                    f"{name}={value!r} 含可疑真实风格前缀 {hint!r}"
                )
    # 超长连续数字（≥8 位视为疑似身份证 / 手机号 / 长 ID）
    for name, value in fields_to_check.items():
        if value and re.search(r"\d{%d,}" % max_real_chars, value):
            raise SchemaFieldError(
                f"{name}={value!r} 含 {max_real_chars}+ 连续数字，疑似真实风格 ID"
            )


__all__ = [
    # 命名空间 / 常量
    "FHIR_PARAGRAPH_META_NAMESPACE",
    "EXT_PARAGRAPH_ID",
    "EXT_TEXT",
    "EXT_AGENT_ID",
    "EXT_PROMPT_HASH",
    "EXT_HOSPITAL_ID",
    "EXT_CREATED_AT",
    "EXT_SIGNING_KEY_REF",
    "EXPECTED_META_EXTENSION_URLS",
    "REQUIRED_META_FIELDS",
    # 数据契约（re-export）
    "ParagraphMeta",
    "EmbeddedParagraph",
    "FallbackPath",
    "make_demo_meta",
    "embedded_to_dict",
    # 异常
    "SchemaError",
    "SchemaFieldError",
    "SchemaFrozenViolationError",
    # 公开 API
    "meta_to_fhir_extension",
    "meta_from_fhir_extension",
    "ensure_frozen_or_raise",
    "build_combined_extension",
    "assert_placeholder_safe",
]
