"""payload 规范化模块（task 21 深实现）。

设计要点
========

* 验签要求被签名字节串在签名端与验签端**完全一致**。若不规范化 JSON，
  Python ``json.dumps`` 会因字段序、ensure_ascii、separators 等差异产生
  不同字节串，使 Ed25519 验签在跨进程 / 跨语言时直接失败。
* 本模块定义 ``canonical_payload(meta)`` 函数，按 **固定字段序**
  ``(paragraph_id / signed_text / agent_id / prompt_hash / created_at)``
  JSON 序列化，并强制 ``separators=(',', ':')`` + UTF-8。
* 实际算法实现在 :mod:`emr_ai_watermark.crypto` 中；本模块为「独立 API
  surface」重新导出，便于::

      from emr_ai_watermark.payload_canon import canonical_payload, PayloadCanonicalError

  与 spec.md §4.2 字段契约对齐。

字段顺序
========

固定为以下顺序（顺序敏感 — 详见 :data:`CANONICAL_PAYLOAD_FIELDS`）：

1. ``paragraph_id``
2. ``signed_text``
3. ``agent_id``
4. ``prompt_hash``
5. ``created_at``

任何附加字段会被忽略；任何必填字段缺失或为空字符串都会抛
:class:`PayloadCanonicalError`。
"""

from __future__ import annotations

from typing import Any

from .crypto import (
    CANONICAL_PAYLOAD_FIELDS,
    PayloadCanonicalError,
    canonical_payload,
)

__all__ = [
    "CANONICAL_PAYLOAD_FIELDS",
    "PayloadCanonicalError",
    "canonical_payload",
    "hash_canonical_payload",
]


def hash_canonical_payload(meta: dict[str, Any]) -> str:
    """规范化 payload 后计算 SM3 hex 摘要（验签端「再哈希」检查用）。

    等价于 ``sm3_hex(canonical_payload(meta))``，但作为 :mod:`payload_canon`
    的高层 API 暴露，便于签名端 / 验签端引用同一函数。

    Args:
        meta: 字段字典（必须含 5 个规范字段）。

    Returns:
        64 字符小写 hex SM3 摘要。
    """
    # 局部延迟导入：避免循环依赖（sm3_hex 也在 crypto 中定义）。
    from .crypto import sm3_hex

    return sm3_hex(canonical_payload(meta))
