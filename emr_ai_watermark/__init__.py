"""emr-ai-paragraph-watermark

病程 AI 段落级不可见水印工具（M1 双通道水印 + M2 SM3/Ed25519 + M3 FHIR + M4 提取 + M5 OCR +
M6 注册/审计 + M7 Merkle + M8 元数据/报告 + M9 验签分级）。
"""

__version__ = "0.1.0"
__all__ = ["__version__"]

# 公开 API（保持简洁，细节模块自行按需 import）
from . import (
    merkle,  # noqa: F401  - M7 Merkle 锚定
    extract_zwc,  # noqa: F401  - M4 零宽通道独立提取器（task 23）
    extract_ocr_degraded,  # noqa: F401  - M4 OCR 退化文本提取器（task 25）
    verdict,  # noqa: F401  - M9 4 路径 verdict 验证器（task 31）
    report,  # noqa: F401  - M8 月度报告生成器（task 33）
)
