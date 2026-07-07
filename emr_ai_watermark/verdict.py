"""M9 · 4 路径 verdict 验证器（verdict.py）。

本模块是 :mod:`verify` 的 **高层精简入口**：接收最少的参数
（``signed_text / signature / pubkey / registry``），自动从
:func:`extract.extract_paragraph` 反查 derive ``expected_payload``，并调用
:func:`verify.verify_signed_paragraph`，最终只返回 :class:`Verdict` 枚举
（GREEN / YELLOW / RED / UNKNOWN）。

与 :mod:`verify` 的差异
======================

* **更少参数** — 不需要外部 ``expected_payload``；自动从 extract 阶段构造
* **只返回 Verdict** — 不返回完整 ``VerifyResult``；适合「快速判定 → CLI / API 业务层」
* **可选 detail 变体** — :func:`verify_with_verdict_detail` 同时返回
  ``reasons[]`` / ``matched_*`` / ``zwc_bit_tampered`` 等审计字段

本模块对外暴露三个核心 API：

1. :func:`verify_with_verdict` — 4 路径快速判定 → :class:`Verdict`
2. :func:`verify_with_verdict_detail` — 同上 + 详情 → :class:`VerdictDetail`
3. :func:`_detect_zwc_bit_tamper` — 独立 zwc bit 篡改检测（半公开工具）

分级判定表
==========

============================  =====================  ==================
fallback_path                 signature_valid=True    signature_valid=False
============================  =====================  ==================
``both``                      GREEN                   RED (短路)
``zwc_only``                  YELLOW                  RED (短路)
``paraphrase_only``           YELLOW                  RED (短路)
``neither``                   UNKNOWN (不冒充通过)     RED (短路)
``zwc_bit_replaced``           RED (短路)              RED (短路)
``pubkey_unreadable``         RED (短路)              RED (短路)
``allow_list_mismatch``       RED (短路)              RED (短路)
============================  =====================  ==================

「不冒充通过」硬约束
===================

当 ``fallback_path == NEITHER`` 时，禁止任何 GREEN / YELLOW 冒充通过；
即便 Ed25519 签名成功，verdict 仍强制为 UNKNOWN（_level_for 在 verify.py
中已实现）。本模块在 derived ``expected_payload`` 后**复用**
``verify_signed_paragraph`` 完成验签 + 篡改检测，避免重复实现。

``created_at`` 字段对齐
=======================

``extract.matched_created_at`` 仅返回 ``YYYY-MM`` 格式（因为零宽通道只
编码 2 字节月份）。若签名方在原 canonical_payload 中使用了完整 ISO 8601
字符串，则可通过 ``created_at`` 显式传入完整字符串以保证签名验证。
本模块默认使用 ``created_at`` kwarg → ``extract.matched_created_at`` →
空字符串 的优先级链。

反拟真纪律
==========

* 严禁在测试中混入真实 patient_id / 真实身份证号 / 真实批号效期
* 关键字段仅做格式校验（hex / YYYY-MM），不假设具体 SM3 输出
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Union

from .embed import FallbackPath
from .extract import ExtractResult, Verdict, extract_paragraph
from .paraphrase import ParaphraseDiff
from .registry import PromptRegistry
from .verify import (
    VerifyConfigError,
    expected_zwc_payload_from_dict,
    verify_signed_paragraph,
)
from .zwc import ZwcError, decode_zwc_to_payload, has_zwc

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class VerdictError(Exception):
    """verdict 模块通用异常基类。"""


class VerdictConfigError(VerdictError):
    """verdict 配置错误（参数非法 / 必填字段缺失）。"""


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class VerdictDetail:
    """:func:`verify_with_verdict_detail` 的输出：Verdict + 详情。

    Attributes:
        verdict: 4 路径分级（GREEN / YELLOW / RED / UNKNOWN）。
        reasons: 人可读判定原因列表（按顺序拼接，便于审计追溯）。
        matched_agent_id: 命中 agent_id；RED/UNKNOWN 时可能为 None。
        matched_prompt_hash: 命中 prompt_hash；同上。
        matched_created_at: 命中 created_at（YYYY-MM）。
        fallback_path: 4 路径降级枚举。
        signature_valid: 验签结论（None = 未验签；True / False = 验签结果）。
        zwc_extracted: 零宽通道是否成功提取。
        paraphrase_extracted: 同义通道是否成功命中。
        zwc_bit_tampered: 是否检测到 zwc bit 篡改（独立通道检测）。
        zwc_payload_hex: 提取出的 zwc payload hex（32 字符 = 16 字节）。
        expected_zwc_payload_hex: 期望 zwc payload hex（从 expected_payload 重建）。
    """

    verdict: Verdict = Verdict.UNKNOWN
    reasons: list[str] = field(default_factory=list)
    matched_agent_id: Optional[str] = None
    matched_prompt_hash: Optional[str] = None
    matched_created_at: Optional[str] = None
    fallback_path: FallbackPath = FallbackPath.NEITHER
    signature_valid: Optional[bool] = None
    zwc_extracted: bool = False
    paraphrase_extracted: bool = False
    zwc_bit_tampered: bool = False
    zwc_payload_hex: str = ""
    expected_zwc_payload_hex: str = ""

    @property
    def is_green(self) -> bool:
        """便捷判断：是否 GREEN（双通道命中 + 签名通过）。"""
        return self.verdict == Verdict.GREEN

    @property
    def is_yellow(self) -> bool:
        """便捷判断：是否 YELLOW（单通道命中 + 签名通过）。"""
        return self.verdict == Verdict.YELLOW

    @property
    def is_red(self) -> bool:
        """便捷判断：是否 RED（签名失败 / 篡改 / 字段不匹配）。"""
        return self.verdict == Verdict.RED

    @property
    def is_unknown(self) -> bool:
        """便捷判断：是否 UNKNOWN（不冒充通过）。"""
        return self.verdict == Verdict.UNKNOWN

    def short_reason(self) -> str:
        """返回单行人可读判定原因，便于日志 / CLI 摘要。"""
        return " | ".join(self.reasons) if self.reasons else "(no reasons)"

    def to_dict(self) -> dict:
        """序列化为 JSON-safe 字典（供 audit / report 复用）。"""
        return {
            "verdict": self.verdict.value,
            "matched_agent_id": self.matched_agent_id,
            "matched_prompt_hash": self.matched_prompt_hash,
            "matched_created_at": self.matched_created_at,
            "fallback_path": self.fallback_path.value,
            "signature_valid": self.signature_valid,
            "zwc_extracted": self.zwc_extracted,
            "paraphrase_extracted": self.paraphrase_extracted,
            "zwc_bit_tampered": self.zwc_bit_tampered,
            "zwc_payload_hex": self.zwc_payload_hex,
            "expected_zwc_payload_hex": self.expected_zwc_payload_hex,
            "reason": self.short_reason(),
        }


# ---------------------------------------------------------------------------
# 内部辅助：从 extract 结果派生 expected_payload
# ---------------------------------------------------------------------------


def _derive_expected_payload(
    extract_res: ExtractResult,
    paragraph_id: str,
    signed_text: str,
    created_at_override: Optional[str] = None,
) -> dict:
    """从 :class:`ExtractResult` 派生 ``expected_payload`` 字典。

    Args:
        extract_res: :func:`extract.extract_paragraph` 的输出。
        paragraph_id: 段落 ID。
        signed_text: 实际带水印文本（保证 canonical_payload 与签名时一致）。
        created_at_override: 可选的 created_at 覆盖值（用于完整 ISO 8601 场景）；
            ``None`` 时使用 ``extract_res.matched_created_at``，再退到空串。

    Returns:
        5 字段 dict，键顺序遵循 :data:`CANONICAL_PAYLOAD_FIELDS`。
    """
    if created_at_override is not None:
        ca = created_at_override
    else:
        ca = extract_res.matched_created_at or ""
    return {
        "paragraph_id": paragraph_id,
        "signed_text": signed_text,
        "agent_id": extract_res.matched_agent_id or "",
        "prompt_hash": extract_res.matched_prompt_hash or "",
        "created_at": ca,
    }


# ---------------------------------------------------------------------------
# 篡改检测：_detect_zwc_bit_tamper（task 31 描述）
# ---------------------------------------------------------------------------


def _detect_zwc_bit_tamper(
    signed_text: str,
    expected_payload_hex: str,
) -> bool:
    """检测 zwc payload 是否被篡改。

    策略：从 ``signed_text`` 提取 zwc payload（bytes），与
    ``expected_payload_hex`` 解码后的 bytes 逐字节比对；任一字节不一致 →
    True（视为篡改）。

    Args:
        signed_text: 带水印文本（应含零宽字符流；若不含则视为「无法验证」，
            按保守策略返回 True）。
        expected_payload_hex: 期望 zwc payload hex 字符串（32 字符 = 16 字节）。

    Returns:
        True = 至少 1 字节不一致（或无法检测 / 入参异常）；
        False = payload 与期望完全一致。

    Notes:
        * ``signed_text`` 不含零宽字符 → 返回 True（保守：无法验证视为可疑）
        * ``expected_payload_hex`` 长度 < 32 或非 hex → 返回 True
        * ZwcError（容量 / 格式异常）→ 返回 True
    """
    if not isinstance(signed_text, str):
        return True
    if not isinstance(expected_payload_hex, str):
        return True
    if len(expected_payload_hex) < 32:
        return True
    try:
        expected_bytes = bytes.fromhex(expected_payload_hex[:32])
    except ValueError:
        return True
    if len(expected_bytes) < 16:
        return True
    if not has_zwc(signed_text):
        # 文本不含 zwc → 无法做比特比对；按"无法验证"返回 True（保守）
        return True
    try:
        extracted = decode_zwc_to_payload(signed_text)
    except ZwcError as exc:
        logger.debug("zwc 解码失败（_detect_zwc_bit_tamper）：%s", exc)
        return True
    if len(extracted) < 16:
        return True
    return extracted[:16] != expected_bytes[:16]


# ---------------------------------------------------------------------------
# 主入口：verify_with_verdict_detail（带详情）
# ---------------------------------------------------------------------------


def verify_with_verdict_detail(
    signed_text: str,
    signature: str,
    pub_key: Union[str, Path],
    registry: PromptRegistry,
    *,
    known_diffs: Optional[dict[str, ParaphraseDiff]] = None,
    paragraph_id: str = "",
    created_at: Optional[str] = None,
    allowed_pub_fingerprints: Optional[Iterable[str]] = None,
) -> VerdictDetail:
    """4 路径判定 + 详情版入口（返回 :class:`VerdictDetail`）。

    Args:
        signed_text: 带水印文本（含零宽字符流 + 同义改写 diff）。
        signature: Ed25519 签名 hex。
        pub_key: 公钥 PEM 路径。
        registry: PromptRegistry（用于 extract 阶段反查 agent）。
        known_diffs: ``agent_id → ParaphraseDiff`` 映射。
        paragraph_id: 段落 ID。
        created_at: 可选的 created_at 覆盖值；若签名方使用了完整 ISO 8601
            字符串，可在此显式传入以保证签名验证（默认使用
            ``extract.matched_created_at`` 退到空串）。
        allowed_pub_fingerprints: 公钥指纹 allow-list。

    Returns:
        :class:`VerdictDetail` 实例，含 verdict + reasons + matched_* +
        zwc_bit_tampered 等审计字段。

    Raises:
        VerdictConfigError: 入参非法（signed_text 非 str / signature 空 /
            registry 为 None）。

    Notes:
        * 双通道未命中 + 签名通过 → UNKNOWN（**不冒充通过**）
        * 签名无效 / zwc bit 替换 / 字段不一致 → RED（短路）
        * 双通道命中 + 签名有效 → GREEN
        * 单通道命中 + 签名有效 → YELLOW
        * 本函数**不**捕获 :class:`VerifyConfigError` 的 pubkey 异常，
          而是把这些异常在内部转为 RED + 短路 reasons（便于 CLI 友好）
    """
    # ------------------------------------------------------------------
    # 0. 入参校验
    # ------------------------------------------------------------------
    if not isinstance(signed_text, str):
        raise VerdictConfigError(
            f"signed_text 必须为 str，实际 {type(signed_text).__name__}"
        )
    if not isinstance(signature, str) or not signature:
        raise VerdictConfigError("signature 必须为非空字符串")
    if registry is None:
        raise VerdictConfigError("registry 必填（用于 extract 阶段反查）")

    # ------------------------------------------------------------------
    # 1. 先跑 extract 拿 matched_agent_id / matched_prompt_hash / matched_created_at
    # ------------------------------------------------------------------
    extract_res: ExtractResult = extract_paragraph(
        signed_text,
        registry=registry,
        known_diffs=known_diffs,
        paragraph_id=paragraph_id,
        output_mode="verbose",
    )

    # ------------------------------------------------------------------
    # 2. 从 extract 派生 expected_payload（关键：signed_text 透传保证 sig 匹配）
    # ------------------------------------------------------------------
    expected_dict = _derive_expected_payload(
        extract_res, paragraph_id, signed_text, created_at
    )

    # ------------------------------------------------------------------
    # 3. 重建 expected zwc payload（独立通道 B，与 canonical_bytes 解耦）
    # ------------------------------------------------------------------
    expected_zwc_bytes: bytes = b""
    expected_zwc_hex: str = ""
    try:
        expected_zwc_bytes = expected_zwc_payload_from_dict(expected_dict)
        expected_zwc_hex = expected_zwc_bytes.hex()
    except Exception as exc:  # noqa: BLE001
        logger.debug("expected_zwc_payload 派生失败：%s", exc)
        expected_zwc_hex = ""

    # ------------------------------------------------------------------
    # 4. 独立 zwc bit 篡改检测（仅在文本含 zwc 时启用；避免对 paraphrase_only 误判）
    # ------------------------------------------------------------------
    zwc_bit_tampered = False
    if has_zwc(signed_text) and expected_zwc_bytes:
        zwc_bit_tampered = _detect_zwc_bit_tamper(signed_text, expected_zwc_hex)

    # ------------------------------------------------------------------
    # 5. 调 verify_signed_paragraph（拿完整 VerifyResult，复用 M9 验签 + 篡改链）
    # ------------------------------------------------------------------
    reasons: list[str] = []
    try:
        verify_res = verify_signed_paragraph(
            signed_text=signed_text,
            signature=signature,
            pub_key=pub_key,
            expected_payload=expected_dict,
            registry=registry,
            known_diffs=known_diffs,
            paragraph_id=paragraph_id,
            allowed_pub_fingerprints=allowed_pub_fingerprints,
            output_mode="verbose",
        )
        reasons.extend(verify_res.reasons)
    except VerifyConfigError as exc:
        # pubkey 缺失 / 不可读 → 短路 RED（不冒充通过）
        return VerdictDetail(
            verdict=Verdict.RED,
            reasons=[f"verify_signed_paragraph 配置错误：{exc}", *reasons],
            fallback_path=extract_res.fallback_path,
            matched_agent_id=None,
            matched_prompt_hash=None,
            matched_created_at=None,
            zwc_bit_tampered=zwc_bit_tampered,
            expected_zwc_payload_hex=expected_zwc_hex,
        )

    # ------------------------------------------------------------------
    # 6. 兜底：若独立 zwc bit 篡改检测发现篡改但 verify 未触发 RED，强制 RED
    # ------------------------------------------------------------------
    if zwc_bit_tampered and verify_res.level != Verdict.RED:
        reasons.append(
            f"verdict: 独立 zwc bit 篡改检测 "
            f"（extracted={verify_res.zwc_payload_hex[:32]} "
            f"expected={expected_zwc_hex}） → 强制 RED"
        )
        final_verdict = Verdict.RED
    else:
        final_verdict = verify_res.level

    return VerdictDetail(
        verdict=final_verdict,
        reasons=reasons,
        matched_agent_id=verify_res.matched_agent_id,
        matched_prompt_hash=verify_res.matched_prompt_hash,
        matched_created_at=verify_res.matched_created_at,
        fallback_path=verify_res.fallback_path,
        signature_valid=verify_res.signature_valid,
        zwc_extracted=verify_res.zwc_extracted,
        paraphrase_extracted=verify_res.paraphrase_extracted,
        zwc_bit_tampered=zwc_bit_tampered,
        zwc_payload_hex=verify_res.zwc_payload_hex,
        expected_zwc_payload_hex=expected_zwc_hex,
    )


# ---------------------------------------------------------------------------
# 主入口：verify_with_verdict（精简版，只返回 Verdict）
# ---------------------------------------------------------------------------


def verify_with_verdict(
    signed_text: str,
    signature: str,
    pub_key: Union[str, Path],
    registry: PromptRegistry,
    *,
    known_diffs: Optional[dict[str, ParaphraseDiff]] = None,
    paragraph_id: str = "",
    created_at: Optional[str] = None,
    allowed_pub_fingerprints: Optional[Iterable[str]] = None,
) -> Verdict:
    """简化版 4 路径 verdict 验证器 — 仅返回 :class:`Verdict` 枚举。

    与 :func:`verify.verify_signed_paragraph` 的差异：

    * **不接收 ``expected_payload`` 参数** — 自动从
      :func:`extract.extract_paragraph` 派生（无需调用方提供 agent_id /
      prompt_hash / created_at）
    * **只返回 Verdict** — 不返回完整 ``VerifyResult``；适合「快速判定 →
      CLI / API 业务层」的轻量调用场景

    Args:
        signed_text: 带水印文本（含零宽字符流 + 同义改写）。
        signature: Ed25519 签名 hex。
        pub_key: 公钥 PEM 路径。
        registry: PromptRegistry（用于 extract 阶段反查 agent）。
        known_diffs: ``agent_id → ParaphraseDiff`` 映射。
        paragraph_id: 段落 ID。
        created_at: 可选 created_at 覆盖（签名方使用完整 ISO 8601 时需显式传入）；
            ``None`` 时使用 ``extract.matched_created_at`` → 空串 优先级链。
        allowed_pub_fingerprints: 公钥指纹 allow-list（不匹配 → 短路 RED）。

    Returns:
        :class:`Verdict` 枚举：GREEN / YELLOW / RED / UNKNOWN。

    Notes:
        * 双通道命中 + 签名通过 → GREEN
        * 单通道命中 + 签名通过 → YELLOW
        * 签名无效 / zwc bit 篡改 / 字段不一致 / pubkey 缺失 → RED（短路）
        * 双通道未命中 + 签名通过 → UNKNOWN（**严禁冒充通过**）
    """
    detail = verify_with_verdict_detail(
        signed_text=signed_text,
        signature=signature,
        pub_key=pub_key,
        registry=registry,
        known_diffs=known_diffs,
        paragraph_id=paragraph_id,
        created_at=created_at,
        allowed_pub_fingerprints=allowed_pub_fingerprints,
    )
    return detail.verdict


__all__ = [
    "Verdict",
    "VerdictError",
    "VerdictConfigError",
    "VerdictDetail",
    "verify_with_verdict",
    "verify_with_verdict_detail",
    "_detect_zwc_bit_tamper",
]