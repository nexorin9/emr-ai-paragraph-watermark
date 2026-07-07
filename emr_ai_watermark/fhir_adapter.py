"""M3 · FHIR R4 DocumentReference 适配层（fhir_adapter.py）。

本模块把 **M1 嵌入器**（``embed.EmbeddedParagraph``）与 **FHIR R4
``DocumentReference``** 资源做双向映射，让 mock EMR 与下游消费端可以：

* 在 ``DocumentReference.extension`` 里读取 5 个 AI 水印扩展
  （``ai-watermark-*``）并把 ``content.attachment.data`` 当作含水印的文本；
* 把任意来自 FHIR 查询响应（``Bundle.entry[*].resource``）的 JSON 解析回
  ``EmbeddedParagraph``，供 M4 ``extract`` 与 M9 ``verify`` 反查。

命名空间（强制）：
    所有 AI 水印扩展都挂在 ``https://example.org/fhir/ai-watermark`` 命名
    空间下，扩展字段名严格按 spec.md §3.3 列出的 5 个：

        1. ``ai-watermark-zwc-payload``      (valueString,  hex)
        2. ``ai-watermark-paraphrase-diff``  (valueString,  JSON)
        3. ``ai-watermark-signature``        (valueString,  hex)
        4. ``ai-watermark-agent-id``         (valueString)
        5. ``ai-watermark-prompt-hash``      (valueString,  64-char hex)

    任何来自外部的扩展若 ``url`` 不在上述集合中，会被 ``_validate_url``
    拒收（``FHIRExtensionError``），以避免把任意第三方扩展当成 AI 水印
    字段造成误归属。

兼容 / 降级：
    * FHIR 端 extension 是可选的 — 5 个字段均可缺失，缺字段时 ``from_fhir_query``
      仍能解析，但 ``EmbeddedParagraph`` 对应字段留空（fallback_path 由调用方
      自行推断）。
    * DocumentReference 必需字段 ``status`` 与 ``content`` 由本模块填充占位
      值（``status="current"``、``content[0].attachment.contentType="text/plain"``、
      ``content[0].attachment.data`` base64 编码后的 ``signed_text``）。
    * fhir.resources Pydantic 校验失败时抛 ``FHIRExtensionError``，避免把
      库内部的 ValidationError 直接泄漏到业务层。

反拟真纪律：
    * 任何 from / to 接口都不生成具体住院号 / 身份证号 / 真实风格批号；
    * ``description`` 与 ``content.attachment.title`` 优先采用 ``paragraph_id`` /
      ``agent_id`` / 占位符 ``<EXAMPLE_HOSPITAL>`` 等可识别占位。
"""

from __future__ import annotations

import base64
import json
import logging
import re
from typing import Iterable

from fhir.resources.documentreference import DocumentReference
from fhir.resources.extension import Extension

from .embed import EmbeddedParagraph, FallbackPath

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 命名空间 / 扩展字段定义
# ---------------------------------------------------------------------------


FHIR_AI_WATERMARK_NAMESPACE = "https://example.org/fhir/ai-watermark"

# 5 个 AI 水印扩展字段（按 spec.md §3.3 顺序）
EXT_ZWC_PAYLOAD = f"{FHIR_AI_WATERMARK_NAMESPACE}#ai-watermark-zwc-payload"
EXT_PARAPHRASE_DIFF = f"{FHIR_AI_WATERMARK_NAMESPACE}#ai-watermark-paraphrase-diff"
EXT_SIGNATURE = f"{FHIR_AI_WATERMARK_NAMESPACE}#ai-watermark-signature"
EXT_AGENT_ID = f"{FHIR_AI_WATERMARK_NAMESPACE}#ai-watermark-agent-id"
EXT_PROMPT_HASH = f"{FHIR_AI_WATERMARK_NAMESPACE}#ai-watermark-prompt-hash"

# 字段全集（用于 namespace / 必备性校验）
EXPECTED_EXTENSION_URLS: tuple[str, ...] = (
    EXT_ZWC_PAYLOAD,
    EXT_PARAPHRASE_DIFF,
    EXT_SIGNATURE,
    EXT_AGENT_ID,
    EXT_PROMPT_HASH,
)


# ---------------------------------------------------------------------------
# 异常体系
# ---------------------------------------------------------------------------


class FHIRExtensionError(Exception):
    """FHIR 扩展字段缺失 / 非法 / namespace 失配时抛出。"""


# ---------------------------------------------------------------------------
# 内部：扩展 ↔ EmbeddedParagraph 字段映射
# ---------------------------------------------------------------------------


_PROMPT_HASH_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _ext(url: str, value: str | None) -> Extension | None:
    """构造一个 ``Extension(url=..., valueString=...)``，value 为空时跳过。"""
    if value is None or value == "":
        return None
    return Extension(url=url, valueString=value)


def _build_extensions(embedded: EmbeddedParagraph) -> list[Extension]:
    """从 ``EmbeddedParagraph`` 构造 5 个 AI 水印扩展。

    设计选择：
        * 5 个扩展字段在 ``EmbeddedParagraph`` 中允许为空字符串（代表「未嵌入
          该通道」）；但 FHIR 的 ``valueString`` 字段用 ``[\\S]+`` 限制不可空，
          因此本模块对**空字符串字段跳过创建 Extension**（等价于「该字段缺
          失」语义）。``from_fhir_query`` 端对缺失 extension 返回 ``""``，与
          「空字符串字段」语义一致；故 round-trip 仍是闭包。
        * ``paraphrase_diff`` 永远非空（即便所有 list 为空也有 engine/model_id
          字段），因此该扩展总是写入。
        * ``fallback_path`` 由 5 个扩展字段的存在与否推断；该推断与
          ``EmbeddedParagraph.fallback_path`` 完全一致。
    """
    extensions: list[Extension] = []

    # 1) zwc_payload：有值才写入
    if embedded.zwc_payload:
        extensions.append(
            Extension(url=EXT_ZWC_PAYLOAD, valueString=embedded.zwc_payload)
        )

    # 2) paraphrase_diff：永远写入（JSON 序列化必定非空）
    extensions.append(
        Extension(
            url=EXT_PARAPHRASE_DIFF,
            valueString=json.dumps(
                embedded.paraphrase_diff.to_json(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
    )

    # 3) signature：有值才写入
    if embedded.signature:
        extensions.append(Extension(url=EXT_SIGNATURE, valueString=embedded.signature))

    # 4) agent_id：有值才写入
    if embedded.agent_id:
        extensions.append(Extension(url=EXT_AGENT_ID, valueString=embedded.agent_id))

    # 5) prompt_hash：有值且为合法 64 hex 才写入
    if embedded.prompt_hash and _PROMPT_HASH_RE.match(embedded.prompt_hash):
        extensions.append(
            Extension(url=EXT_PROMPT_HASH, valueString=embedded.prompt_hash)
        )

    return extensions


def _ext_url(ext: Extension | dict) -> str:
    """从 ``Extension`` 实例或 dict 中提取 url，兼容 Pydantic v1/v2 + dict 形式。"""
    if isinstance(ext, dict):
        return str(ext.get("url", ""))
    return str(getattr(ext, "url", "") or "")


def _ext_value_string(ext: Extension | dict) -> str | None:
    """从 ``Extension`` 实例或 dict 中提取 ``valueString``。"""
    if isinstance(ext, dict):
        value = ext.get("valueString")
        return None if value is None else str(value)
    value = getattr(ext, "valueString", None)
    return None if value is None else str(value)


def _extract_extension_value(
    extensions: Iterable[Extension | dict] | None, expected_url: str
) -> str | None:
    """从 extension 列表中找到 ``expected_url`` 对应的 ``valueString``。

    * 找不到：返回 ``None``（不抛异常，与「字段缺失」语义一致）；
    * 找到但 ``valueString`` 为空：返回 ``""``；
    * 找到但 ``valueString`` 为 ``None``：返回 ``""``。
    """
    if not extensions:
        return None
    for ext in extensions:
        if _ext_url(ext) != expected_url:
            continue
        value = _ext_value_string(ext)
        if value is None:
            return ""
        return value
    return None


def _validate_extension_namespace(
    extensions: Iterable[Extension | dict] | None,
) -> None:
    """校验：仅允许出现 5 个 AI 水印扩展 URL；其他 URL 抛 ``FHIRExtensionError``。

    允许空列表（即一段干净的 FHIR DocumentReference，没有 AI 水印扩展）。
    """
    if not extensions:
        return
    bad = [_ext_url(ext) for ext in extensions if _ext_url(ext) not in EXPECTED_EXTENSION_URLS]
    if bad:
        raise FHIRExtensionError(
            f"出现非 AI 水印扩展 namespace 字段: {bad!r}; "
            f"仅允许 {EXPECTED_EXTENSION_URLS}"
        )


# ---------------------------------------------------------------------------
# 公开 API：to_fhir_document_reference
# ---------------------------------------------------------------------------


def to_fhir_document_reference(embedded: EmbeddedParagraph) -> dict:
    """把 ``EmbeddedParagraph`` 序列化为 FHIR R4 ``DocumentReference`` JSON dict。

    关键约束：
        * ``status="current"``（FHIR 必填，否则 Pydantic 校验失败）；
        * ``content[0].attachment.contentType="text/plain"``；
        * ``content[0].attachment.data`` 为 ``base64(signed_text)``；
        * ``content[0].attachment.title`` 使用 ``paragraph_id``；
        * 5 个 AI 水印扩展挂在 ``DocumentReference.extension`` 下；
        * ``description`` 使用 ``<paragraph_id> <fallback_path>`` 摘要；
        * ``subject.reference = "Patient/<hospital_id>"`` 占位（不编造真实
          住院号 / 身份证号）。

    Args:
        embedded: 嵌入后的段落（来自 ``embed_paragraph``）。

    Returns:
        ``dict`` —— 可直接 ``json.dumps`` 或经 Pydantic ``DocumentReference(**d)``
        反序列化的合法 FHIR JSON。

    Raises:
        FHIRExtensionError: 仅在内部组装阶段出错时抛出（实际不会 — 本函数
            容忍空字段）。
    """
    try:
        extensions = _build_extensions(embedded)
        encoded_text = base64.b64encode(
            (embedded.signed_text or "").encode("utf-8")
        ).decode("ascii")

        doc = DocumentReference(
            status="current",
            description=(
                f"{embedded.paragraph_id} {embedded.fallback_path.value} "
                f"agent={embedded.agent_id or '<UNKNOWN>'}"
            ),
            content=[
                {
                    "attachment": {
                        "contentType": "text/plain",
                        "title": embedded.paragraph_id,
                        "data": encoded_text,
                    }
                }
            ],
            subject={
                "reference": f"Patient/{embedded.hospital_id or '<EXAMPLE_HOSPITAL>'}"
            },
            extension=extensions,
        )
        return doc.dict()
    except FHIRExtensionError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise FHIRExtensionError(
            f"to_fhir_document_reference 组装失败: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# 公开 API：from_fhir_query
# ---------------------------------------------------------------------------


def from_fhir_query(payload: dict) -> EmbeddedParagraph:
    """从 FHIR 查询响应（``dict``）反序列化回 ``EmbeddedParagraph``。

    兼容：
        * ``payload`` 是经 Pydantic ``.dict()`` 出来的字典；
        * ``payload`` 是 ``Bundle.entry[0].resource`` 的内嵌字典；
        * ``payload["extension"]`` 缺字段时填默认值（不强求 5 字段全齐）。

    异常：
        * ``FHIRExtensionError``：payload 缺 ``content`` 或 ``attachment.data`` /
          ``contentType`` 不为 ``text/plain``，或 extension 出现非 AI 水印
          命名空间 URL。
    """
    if not isinstance(payload, dict):
        raise FHIRExtensionError(
            f"payload 必须是 dict，实际 {type(payload).__name__}"
        )

    # 0) namespace 预校验（在 Pydantic 解析前先卡掉非法扩展）
    _validate_extension_namespace(payload.get("extension"))

    # 0.5) 预处理：剥离 valueString 为空的扩展，避免 Pydantic 因
    # ``[\\S]+`` pattern 校验失败（FHIR 的 valueString 不允许空）。
    raw_extensions = payload.get("extension") or []
    filtered_extensions: list[dict] = []
    for ext in raw_extensions:
        if not isinstance(ext, dict):
            continue
        if ext.get("url") in EXPECTED_EXTENSION_URLS and not ext.get("valueString"):
            # 空 valueString 的 AI 水印扩展 → 视为「字段缺失」，跳过
            continue
        filtered_extensions.append(ext)
    # 用过滤后的扩展构造 payload（Pydantic 仅看 ext.url + valueString）
    payload_for_parse = dict(payload)
    payload_for_parse["extension"] = filtered_extensions

    # 1) 用 Pydantic 做严格 FHIR 校验（缺 status / content 等会抛 ValidationError）
    try:
        doc = DocumentReference(**payload_for_parse)
    except Exception as exc:  # noqa: BLE001
        raise FHIRExtensionError(
            f"DocumentReference Pydantic 解析失败: {exc}"
        ) from exc

    # 2) 解码 content.attachment.data → signed_text
    if not doc.content:
        raise FHIRExtensionError("DocumentReference.content 为空")
    try:
        first_content = doc.content[0]
        # fhir.resources 中 content 是 list[DocumentReferenceContentType]
        # 取出 attachment 的 dict 表示
        attachment = (
            first_content.attachment.dict()
            if hasattr(first_content, "attachment")
            else first_content["attachment"]
        )
    except (AttributeError, KeyError, TypeError) as exc:
        raise FHIRExtensionError(
            f"DocumentReference.content[0].attachment 解析失败: {exc}"
        ) from exc

    if not attachment:
        raise FHIRExtensionError("content[0].attachment 缺失")
    content_type = attachment.get("contentType", "")
    if content_type and content_type != "text/plain":
        raise FHIRExtensionError(
            f"content[0].attachment.contentType 必须为 text/plain，实际 {content_type!r}"
        )
    b64_data = attachment.get("data", "")
    if b64_data is None or b64_data == "":
        # 无 attachment data → 占位空字符串
        signed_text = ""
    else:
        try:
            signed_text = base64.b64decode(b64_data).decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            raise FHIRExtensionError(
                f"content[0].attachment.data base64 解码失败: {exc}"
            ) from exc

    # 3) 解 5 个 extension
    extensions = list(doc.extension or [])
    zwc_payload = _extract_extension_value(extensions, EXT_ZWC_PAYLOAD) or ""
    paraphrase_diff_raw = _extract_extension_value(extensions, EXT_PARAPHRASE_DIFF)
    signature = _extract_extension_value(extensions, EXT_SIGNATURE) or ""
    agent_id = _extract_extension_value(extensions, EXT_AGENT_ID) or ""
    prompt_hash_raw = _extract_extension_value(extensions, EXT_PROMPT_HASH) or ""

    # 4) 规范化 prompt_hash（小写；非 64 字符 hex → 留空串）
    prompt_hash = prompt_hash_raw.lower() if prompt_hash_raw else ""
    if prompt_hash and not _PROMPT_HASH_RE.match(prompt_hash):
        logger.warning(
            "FHIR extension prompt_hash 不是 64 字符 hex（已置空）: %r",
            prompt_hash_raw,
        )
        prompt_hash = ""

    # 5) 重建 ParaphraseDiff（默认 fallback 当字段缺失时填 'none' engine）
    from .paraphrase import ParaphraseDiff

    if paraphrase_diff_raw:
        try:
            diff_dict = json.loads(paraphrase_diff_raw)
            paraphrase_diff = ParaphraseDiff(
                before=tuple(diff_dict.get("before", ())),
                after=tuple(diff_dict.get("after", ())),
                positions=tuple(
                    tuple(p) for p in diff_dict.get("positions", ())
                ),
                engine=str(diff_dict.get("engine", "none")),
                model_id=str(diff_dict.get("model_id", "")),
            )
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning(
                "FHIR extension paraphrase_diff JSON 解析失败（已置空）: %s", exc
            )
            paraphrase_diff = ParaphraseDiff(
                before=(), after=(), positions=(), engine="none", model_id=""
            )
    else:
        paraphrase_diff = ParaphraseDiff(
            before=(), after=(), positions=(), engine="none", model_id=""
        )

    # 6) fallback_path 反推：zwc 与 paraphrase 都有 fingerprint → both；
    #    仅 zwc → zwc_only；仅 paraphrase → paraphrase_only；都无 → neither。
    has_zwc = bool(zwc_payload)
    has_diff = bool(paraphrase_diff.before)
    if has_zwc and has_diff:
        fallback_value = "both"
    elif has_zwc and not has_diff:
        fallback_value = "zwc_only"
    elif has_diff and not has_zwc:
        fallback_value = "paraphrase_only"
    else:
        fallback_value = "neither"

    # 7) paragraph_id 从 attachment.title 推断（fallback 为 description 截取）
    title = attachment.get("title") or ""
    if not title:
        # 从 description 取首段
        title = (doc.description or "").split(" ", 1)[0] if doc.description else ""

    # 8) created_at 暂存 description（不强行 ISO 解析；保留原始字符串）
    created_at = ""
    if doc.date:
        # doc.date 是 datetime 实例
        try:
            created_at = doc.date.isoformat()
        except Exception:  # noqa: BLE001
            created_at = str(doc.date)

    hospital_id = ""
    if doc.subject and getattr(doc.subject, "reference", None):
        # reference = "Patient/<hospital_id>"
        ref = doc.subject.reference
        if "/" in ref:
            hospital_id = ref.split("/", 1)[1]
        else:
            hospital_id = ref

    return EmbeddedParagraph(
        paragraph_id=title or "<UNKNOWN_PARAGRAPH>",
        original_text="",  # FHIR DocumentReference 不携带原文（避免冗余存储）
        signed_text=signed_text,
        signature=signature,
        zwc_payload=zwc_payload,
        paraphrase_diff=paraphrase_diff,
        fallback_path=FallbackPath(fallback_value),
        agent_id=agent_id,
        prompt_hash=prompt_hash,
        created_at=created_at,
        hospital_id=hospital_id,
        notes=f"loaded via FHIR adapter (namespace={FHIR_AI_WATERMARK_NAMESPACE})",
    )


__all__ = [
    "FHIR_AI_WATERMARK_NAMESPACE",
    "EXT_ZWC_PAYLOAD",
    "EXT_PARAPHRASE_DIFF",
    "EXT_SIGNATURE",
    "EXT_AGENT_ID",
    "EXT_PROMPT_HASH",
    "EXPECTED_EXTENSION_URLS",
    "FHIRExtensionError",
    "to_fhir_document_reference",
    "from_fhir_query",
]