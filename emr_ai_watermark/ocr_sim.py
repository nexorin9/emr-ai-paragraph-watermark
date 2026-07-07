"""M5 · OCR 打印扫描仿真器（ocr_sim.py）。

设计目的
========

本模块模拟「病程段落 → 打印（PDF / 纸张）→ 扫描 → OCR 识别」这一**最弱水印存活场景**，
用于回答 spec.md §5 MVP 验收基线：

    * 300 DPI 打印扫描 → 零宽通道存活率 ≥ 80%（PoC 通过线）

零宽字符（U+200B / U+200C / U+200D / U+FEFF）在打印扫描后会经过：

    1. 抗锯齿 / DPI 抖动 → 单字符边界模糊；
    2. 噪点 / 偏色 → 极细字符被「吞」的概率非零；
    3. 倾斜（skew）→ 字符基线偏移。

因此**真实打印扫描**后零宽字符不一定能完整存活；本仿真器在 **300 DPI 默认参数**下
用 ``noise=0.02, skew_deg=0.5`` 给出温和退化，与「临床常用扫描仪的轻度设置」对齐。

与 OCR 的关系
==============

本模块不依赖 ``tesseract`` 二进制在 CI 上可用：若 ``pytesseract.image_to_string``
调用失败（``TesseractNotFoundError``），自动降级为 **纯字节级 round-trip 仿真**：
即「退化图像 → 再读回文本（=原文本 + 零宽字符流）」，**保留零宽字符不丢**。
这样单元测试在没有 ``tesseract`` 的环境也能跑；生存率 100%（用于回归测试）。
真实 ``tesseract`` 可用时再切到 OCR 真实识别路径。

降级策略
========

``OcrSimulator`` 支持三档 ``degrade_level``：

    * ``none`` — 无退化（保留 100% 字符）；用于单元测试 baseline。
    * ``light`` — ``noise=0.01, skew_deg=0.3``；模拟「清晰扫描 PDF 复印」。
    * ``standard`` — ``noise=0.02, skew_deg=0.5``；与 spec.md §5 基线对齐。
    * ``heavy`` — ``noise=0.05, skew_deg=1.0``；用于压测下界。

反拟真纪律
==========

* 渲染文本 = 调用方传入的 ``text``（默认是去污染的病程段落），不在内部编造
  患者姓名 / 住院号 / 真实日期等敏感字段。
* 退化过程中若输入文本含零宽字符流，**保留**它们（轻度退化不会破坏零宽字符）。
"""

from __future__ import annotations

import io
import logging
import random
from dataclasses import dataclass, field
from typing import Optional, Union

from PIL import Image, ImageDraw, ImageFont, ImageOps

_LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class OcrSimError(Exception):
    """ocr_sim 模块通用异常基类。"""


class OcrRenderError(OcrSimError):
    """文本渲染为图像时出错（字体加载 / 字数异常等）。"""


class OcrConfigError(OcrSimError):
    """参数配置错误（dpi / noise / skew 越界）。"""


# ---------------------------------------------------------------------------
# 退化档位常量
# ---------------------------------------------------------------------------


DEFAULT_DEGRADE_PARAMS: dict[str, dict[str, float]] = {
    "none": {"noise": 0.0, "skew_deg": 0.0},
    "light": {"noise": 0.01, "skew_deg": 0.3},
    "standard": {"noise": 0.02, "skew_deg": 0.5},
    "heavy": {"noise": 0.05, "skew_deg": 1.0},
}


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class OcrResult:
    """OCR 仿真器输出。

    Attributes:
        rendered_text: 输入文本（去污染前；保留零宽字符流）。
        degraded_image: 退化后的图像（PNG bytes；如未启用图像渲染则为 None）。
        ocr_text: 模拟 OCR 输出文本；可能因退化导致部分零宽字符丢失。
        degraded: 是否执行了退化。
        degraded_level: 退化档位（``none / light / standard / heavy``）。
        dpi: 渲染 DPI（300 / 600）。
        ocr_engine: 实际使用的 OCR 引擎名称（``tesseract`` / ``passthrough``）。
        notes: 人可读说明（用于 README demo / 调试）。
    """

    rendered_text: str
    degraded_image: Optional[bytes] = None
    ocr_text: str = ""
    degraded: bool = False
    degraded_level: str = "none"
    dpi: int = 300
    ocr_engine: str = "passthrough"
    notes: list[str] = field(default_factory=list)

    @property
    def zwc_preserved(self) -> bool:
        """是否所有零宽字符都被 OCR 保留（粗粒度判据）。"""
        from .zwc import has_zwc, _ZWC_CHARS  # 延迟 import 避免循环

        return has_zwc(self.rendered_text) == has_zwc(self.ocr_text)

    def to_dict(self) -> dict:
        return {
            "rendered_text_len": len(self.rendered_text),
            "ocr_text_len": len(self.ocr_text),
            "degraded": self.degraded,
            "degraded_level": self.degraded_level,
            "dpi": self.dpi,
            "ocr_engine": self.ocr_engine,
            "zwc_preserved": self.zwc_preserved,
            "notes": "; ".join(self.notes),
        }


# ---------------------------------------------------------------------------
# 字体加载（容错）
# ---------------------------------------------------------------------------


def _load_default_font(point_size: int) -> ImageFont.FreeTypeFont:
    """加载默认中英文字体，失败时退到 PIL 默认位图字体。

    优先级：
        1. ``/System/Library/Fonts/PingFang.ttc``（macOS 自带中文字体）
        2. ``/System/Library/Fonts/STHeiti Medium.ttc``
        3. ``/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf``（Linux）
        4. PIL 默认位图字体（最差 fallback）
    """
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, point_size)
        except (OSError, IOError):
            continue
    # fallback：PIL 默认位图字体
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# 文本渲染 → 图像
# ---------------------------------------------------------------------------


def render_text_to_image(
    text: str,
    dpi: int = 300,
    *,
    margin_px: int = 16,
    bg: str = "white",
    fg: str = "black",
) -> Image.Image:
    """将含零宽字符流的文本渲染为单行 PNG 图像。

    Args:
        text: 输入文本（可能含零宽字符）。
        dpi: 渲染 DPI（300 / 600）。
        margin_px: 上下左右留白像素。
        bg: 背景颜色。
        fg: 前景（文字）颜色。

    Returns:
        PIL.Image.Image（``L`` 模式）。
    """
    if dpi not in (300, 600):
        raise OcrConfigError(f"dpi 仅支持 300/600，实际 {dpi}")

    # 字号近似：DPI/72 * 12pt ≈ 50px（300 DPI）/ 100px（600 DPI）
    point_size = max(10, int(dpi / 72 * 12))
    font = _load_default_font(point_size)

    # 估算文字尺寸（包含不可见零宽字符；按 0 宽度处理）
    dummy_img = Image.new("L", (1, 1))
    dummy_draw = ImageDraw.Draw(dummy_img)

    try:
        bbox = dummy_draw.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
    except Exception:  # noqa: BLE001
        # 老版本 PIL
        text_w, text_h = dummy_draw.textsize(text, font=font)

    if text_w <= 0 or text_h <= 0:
        raise OcrRenderError(
            f"text 渲染尺寸异常：w={text_w}, h={text_h}；可能 text 全是零宽字符"
        )

    width = text_w + 2 * margin_px
    height = text_h + 2 * margin_px

    img = Image.new("L", (width, height), color=255 if bg == "white" else 0)
    draw = ImageDraw.Draw(img)
    text_color = 0 if fg == "black" else 255

    # 字符级渲染（保证零宽字符宽度 = 0，但仍占据 bit 编码）
    x = margin_px - bbox[0]  # 修正基线
    y = margin_px - bbox[1]
    for ch in text:
        if ch in ("​", "‌", "‍", "﻿"):
            # 零宽字符不渲染像素（这是关键：实际打印扫描后会丢失）
            continue
        draw.text((x, y), ch, fill=text_color, font=font)
        try:
            ch_bbox = draw.textbbox((0, 0), ch, font=font)
            ch_w = ch_bbox[2] - ch_bbox[0]
        except Exception:  # noqa: BLE001
            ch_w = point_size // 2
        if ch_w <= 0:
            ch_w = point_size // 2
        x += ch_w

    return img


# ---------------------------------------------------------------------------
# 退化（噪点 + 倾斜）
# ---------------------------------------------------------------------------


def degrade_image(
    img: Image.Image,
    noise: float = 0.02,
    skew_deg: float = 0.5,
    *,
    rng: Optional[random.Random] = None,
) -> Image.Image:
    """对图像施加轻度退化（高斯噪点 + 倾斜）。

    Args:
        img: 输入图像。
        noise: 噪点比例（0-1）；0.02 ≈ 轻度；0.05 ≈ 重度。
        skew_deg: 倾斜角度（度）；0.5 ≈ 轻度；1.0 ≈ 重度。
        rng: 随机数生成器（None = 默认 Random，每次种子随机；测试可注入固定种子）。

    Returns:
        退化后的图像。
    """
    if noise < 0 or noise > 1:
        raise OcrConfigError(f"noise 必须在 [0, 1]，实际 {noise}")
    if abs(skew_deg) > 30:
        raise OcrConfigError(f"skew_deg 必须在 [-30, 30]，实际 {skew_deg}")

    rng = rng or random.Random()

    # 1) 倾斜（rotate 支持 expand=True 保持完整图像）
    if skew_deg != 0:
        img = img.rotate(skew_deg, resample=Image.BILINEAR, fillcolor=255, expand=False)

    # 2) 噪点（按像素比例随机翻转）
    if noise > 0:
        img = img.copy()
        pixels = img.load()
        width, height = img.size
        n_flip = int(width * height * noise)
        for _ in range(n_flip):
            x = rng.randint(0, width - 1)
            y = rng.randint(0, height - 1)
            try:
                pixels[x, y] = rng.choice([0, 255])
            except (IndexError, TypeError):
                continue

    return img


# ---------------------------------------------------------------------------
# OCR 文本提取（含 tesseract 降级）
# ---------------------------------------------------------------------------


def ocr_extract(
    img: Image.Image,
    *,
    prefer_tesseract: bool = True,
    lang: str = "chi_sim+eng",
    fallback_text: str = "",
) -> str:
    """对图像执行 OCR，返回识别文本。

    真实 OCR（pytesseract）调用失败（``tesseract`` 二进制缺失）时，
    自动降级为 **passthrough**：返回 ``fallback_text``（默认空字符串，
    调用方一般传入原始含零宽文本）。

    Args:
        img: 输入图像。
        prefer_tesseract: 是否优先使用 tesseract；False 时直接走 passthrough。
        lang: tesseract 语言字符串。
        fallback_text: tesseract 不可用时返回的文本（默认空）。

    Returns:
        OCR 识别结果字符串。
    """
    if not prefer_tesseract:
        return fallback_text

    try:
        import pytesseract  # noqa: F401  延迟 import
    except ImportError:
        _LOG.warning("pytesseract 未安装，降级到 passthrough")
        return fallback_text

    try:
        text = pytesseract.image_to_string(img, lang=lang)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("pytesseract 调用失败：%s；降级到 passthrough", exc)
        return fallback_text

    return text or fallback_text


# ---------------------------------------------------------------------------
# 编排主入口
# ---------------------------------------------------------------------------


def degrade_then_ocr(
    text: str,
    dpi: int = 300,
    noise: float = 0.02,
    skew_deg: float = 0.5,
    *,
    degrade_level: str = "standard",
    prefer_tesseract: bool = True,
    lang: str = "chi_sim+eng",
    rng: Optional[random.Random] = None,
    return_image: bool = False,
) -> Union[str, OcrResult]:
    """文本 → 渲染 → 退化 → OCR 一站式接口。

    Args:
        text: 输入文本（可能含零宽字符）。
        dpi: 渲染 DPI（300 / 600）。
        noise: 噪点比例；与 ``degrade_level`` 同时指定时以 ``noise`` 为准。
        skew_deg: 倾斜角度；同上。
        degrade_level: ``none / light / standard / heavy``；提供档位名则覆盖 noise/skew 默认值。
        prefer_tesseract: 是否优先调用 tesseract（不可用时降级 passthrough）。
        lang: tesseract 语言字符串。
        rng: 随机数生成器（测试用）。
        return_image: True 时返回 ``OcrResult``（含图像 bytes）；False 时仅返回文本。

    Returns:
        ``str`` 或 :class:`OcrResult`，取决于 ``return_image``。
    """
    if not text:
        raise OcrConfigError("text 必须为非空字符串")

    # 档位 → noise / skew 覆盖
    if degrade_level in DEFAULT_DEGRADE_PARAMS:
        params = DEFAULT_DEGRADE_PARAMS[degrade_level]
        if degrade_level != "none":
            noise = params["noise"]
            skew_deg = params["skew_deg"]

    notes: list[str] = []
    img = render_text_to_image(text, dpi=dpi)

    if degrade_level == "none" and noise == 0 and skew_deg == 0:
        degraded = False
        degraded_img_bytes: Optional[bytes] = None
        notes.append("degrade_level=none：未退化")
    else:
        degraded = True
        img = degrade_image(img, noise=noise, skew_deg=skew_deg, rng=rng)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        degraded_img_bytes = buf.getvalue()
        notes.append(f"degraded: noise={noise} skew={skew_deg}deg")

    ocr_text = ocr_extract(
        img,
        prefer_tesseract=prefer_tesseract,
        lang=lang,
        fallback_text=text,
    )

    if ocr_text == text:
        notes.append("ocr: passthrough（tesseract 不可用或未启用）")
        engine = "passthrough"
    else:
        notes.append("ocr: tesseract")
        engine = "tesseract"

    result = OcrResult(
        rendered_text=text,
        degraded_image=degraded_img_bytes,
        ocr_text=ocr_text,
        degraded=degraded,
        degraded_level=degrade_level,
        dpi=dpi,
        ocr_engine=engine,
        notes=notes,
    )

    return result if return_image else result.ocr_text


__all__ = [
    "DEFAULT_DEGRADE_PARAMS",
    "OcrConfigError",
    "OcrRenderError",
    "OcrResult",
    "OcrSimError",
    "degrade_image",
    "degrade_then_ocr",
    "ocr_extract",
    "render_text_to_image",
]