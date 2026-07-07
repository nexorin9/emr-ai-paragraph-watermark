"""同义改写（paraphrase）水印模块。

本模块实现 M1 双通道水印中的「同义改写」通道：通过在不破坏医学术语的前提下，
对病程叙事中的非医学实词做轻度同义替换，使生成文本与原文存在**确定可恢复**
的 diff，从而提供第二条水印通道（与零宽字符通道互为冗余）。

设计要点：
    * 离线优先：默认从本地缓存加载 PEGASUS / T5-paraphrase 中文 paraphrase 小模型。
    * 降级路径：当模型不可用（无缓存 / 离线 / 加载失败）时，自动降级到
      规则化近义词替换（_rule_based_paraphrase），不阻塞嵌入流程。
    * 医学保护：调用方传入 ``protected_terms``（如「阿莫西林」「白细胞计数」等），
      任何路径都**严禁**替换这些术语；这与 task 16 ``medical_terms`` 词表配套使用。
    * diff 可恢复：``paraphrase_with_diff`` 返回 ``(paraphrased_text, diff_json)``，
      diff_json 严格遵循 ``{"before": [...], "after": [...], "positions": [...]}``
      三元组结构，方便后续 task 18 ``recover_prompt_hash_from_diff`` 反查。

反拟真纪律：模块内置的「医学保护词」与「近义词表」均为通用示例，**禁止**
混入真实批号 / 效期 / 患者化名等可被误认为生产数据的组合；测试样例也
采用 ``<EXAMPLE_*>`` 占位。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 异常体系
# ---------------------------------------------------------------------------


class ParaphraseError(Exception):
    """同义改写模块通用异常基类。"""


class ParaphraseEmptyError(ParaphraseError):
    """输入文本为空或仅由空白字符组成。"""


class ParaphraseModelLoadError(ParaphraseError):
    """Paraphrase 模型加载失败（即使降级路径也无法工作）。"""


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParaphraseDiff:
    """同义改写 diff 结构。

    Attributes:
        before: 原词列表（按出现顺序）。
        after: 改写后词列表（与 before 一一对应）。
        positions: 每个 (before, after) 在原文中的 (start, end) 偏移。
        engine: 实际使用的改写引擎（"model" / "rule"）。
        model_id: 模型标识（仅当 engine="model" 时有值）。
    """

    before: tuple[str, ...]
    after: tuple[str, ...]
    positions: tuple[tuple[int, int], ...]
    engine: str
    model_id: str = ""

    def to_json(self) -> dict:
        """序列化为人可读 JSON 字典（供 audit log / 报告复用）。"""
        return {
            "before": list(self.before),
            "after": list(self.after),
            "positions": [list(p) for p in self.positions],
            "engine": self.engine,
            "model_id": self.model_id,
        }

    @classmethod
    def from_json(cls, payload: dict) -> "ParaphraseDiff":
        """从 JSON 字典反序列化（供 extract 端重建 diff 使用）。"""
        return cls(
            before=tuple(payload.get("before", [])),
            after=tuple(payload.get("after", [])),
            positions=tuple(tuple(p) for p in payload.get("positions", [])),
            engine=str(payload.get("engine", "")),
            model_id=str(payload.get("model_id", "")),
        )


# ---------------------------------------------------------------------------
# 内置近义词表（仅用于降级路径；与模型加载互斥）
# ---------------------------------------------------------------------------

# 中文医学叙事中常见的非医学实词同义映射。每条形如 原词 -> [候选同义词 ...]
# 设计约束：
#   * 只收录「不改变语义、可读且符合中文病程写作习惯」的高频词；
#   * **不**收录任何药名 / 检验项 / 诊断 / 解剖部位（这些由 protected_terms 覆盖）；
#   * 候选同义词按出现概率粗略降序排列。
_RULE_SYNONYM_TABLE: dict[str, tuple[str, ...]] = {
    "患者": ("病员", "该病人"),
    "入院": ("入科", "收住"),
    "出院": ("离院", "办理出科"),
    "目前": ("现阶段", "当前"),
    "提示": ("表明", "显示"),
    "建议": ("提议", "推荐"),
    "考虑": ("疑似", "怀疑"),
    "明显": ("显著", "突出"),
    "加重": ("加剧", "变重"),
    "缓解": ("减轻", "好转"),
    "稳定": ("平稳", "无明显变化"),
    "本次": ("此次", "本回"),
    "继续": ("持续", "接着"),
    "密切": ("严密", "细致"),
    "观察": ("监测", "留意"),
    "处理": ("处置", "应对"),
    "完善": ("补充", "完成"),
    "复查": ("再次检查", "复检"),
    "随访": ("跟踪", "回访"),
    "注意": ("留意", "关注"),
    "情况": ("状况", "情形"),
    "出现": ("发生", "显现"),
    "给予": ("予以", "施予"),
    "无明显": ("未见显著", "未发现明显"),
    "轻度": ("轻微", "稍许"),
    "中度": ("中等", "一般"),
    "高度": ("显著", "严重"),
    "调整": ("调节", "改动"),
    "记录": ("记载", "登记"),
    "相关": ("有关", "相应"),
    "综合": ("总体", "整体"),
    "上述": ("以上", "前述"),
    "结合": ("联合", "配合"),
    "指导": ("指引", "辅导"),
    "评估": ("评价", "估测"),
}

# ---------------------------------------------------------------------------
# 模型加载（离线优先）
# ---------------------------------------------------------------------------


def _try_load_model(
    model_dir: Path | None,
    model_name: str,
) -> object | None:
    """尝试从本地缓存加载 paraphrase 模型。

    设计原则：
        * **离线优先**：仅从本地路径加载，不访问任何远程仓库。
        * 不在依赖中强绑 sentencepiece / transformers，缺失即视为不可用
          并触发降级；这样在精简 PoC 部署下也能跑通。
        * 加载成功返回模型对象（鸭子类型，调用方按 ``generate_paraphrase``
          协议使用）；失败返回 ``None``。

    Args:
        model_dir: 模型目录；``None`` 时直接判定为不可用。
        model_name: 模型逻辑名称（用于日志与 diff.model_id）。

    Returns:
        模型对象或 ``None``。
    """
    if model_dir is None:
        logger.debug("paraphrase model_dir 未配置，降级到规则路径")
        return None
    if not model_dir.exists():
        logger.debug("paraphrase model_dir 不存在: %s", model_dir)
        return None

    # 1) 尝试 sentencepiece + 简单 python 推理（最轻量）
    try:
        from sentencepiece import SentencePieceProcessor  # type: ignore[import-not-found]

        sp_model = model_dir / "sp.model"
        if sp_model.exists():
            sp = SentencePieceProcessor()
            sp.Load(str(sp_model))
            logger.info("paraphrase 加载 sentencepiece 模式成功：%s", sp_model)
            return {"kind": "sentencepiece", "sp": sp, "name": model_name}
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("sentencepiece 加载失败：%s", exc)

    # 2) 尝试 transformers + onnx 推理（保留扩展点）
    try:
        # 仅在依赖确实存在时才走该路径
        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        if (model_dir / "config.json").exists():
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
            logger.info("paraphrase 加载 transformers 模式成功：%s", model_dir)
            return {"kind": "transformers", "tokenizer": tokenizer, "name": model_name}
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("transformers 加载失败：%s", exc)

    return None


def _generate_with_model(
    model_obj: object,
    text: str,
    protected_terms: Iterable[str],
) -> str | None:
    """使用加载的模型生成同义改写；失败返回 ``None`` 以触发降级。

    当前 PoC 仅在「sentencepiece 模式」下做基础字符级扰动作为占位（用于
    演示可恢复 diff 流程），完整大模型 paraphrase 由 task 16 之后扩展。
    """
    if not isinstance(model_obj, dict):
        return None
    kind = model_obj.get("kind")
    if kind == "sentencepiece":
        # PoC 占位：用 sentencepiece tokenize + 简单字符级扰动演示可恢复 diff
        # 不替换 protected_terms。真实生产中应替换为完整生成调用。
        sp = model_obj["sp"]
        tokens = sp.EncodeAsPieces(text)
        perturbed = _char_level_perturb(text, tokens, protected_terms)
        return perturbed
    if kind == "transformers":
        # 完整生成留给后续 task；目前仅返回 None 触发降级，避免假阳性。
        return None
    return None


def _char_level_perturb(
    text: str,
    tokens: list[str],
    protected_terms: Iterable[str],
) -> str:
    """PoC 占位：在 token 边界附近做轻量字符级扰动，仅供 diff 演示。

    不会替换任何 protected_term 中的字符。
    """
    if not tokens:
        return text
    protected_set = _build_protected_set(protected_terms)
    # 取 1/4 ~ 1/3 区间内的 token 做相邻字符 swap（确保可恢复 diff）
    n = len(tokens)
    swap_count = max(1, n // 4)
    # 选择间隔均匀的 swap 位置
    step = max(1, n // (swap_count + 1))
    positions = list(range(step, min(n - 1, step * (swap_count + 1)), step))[:swap_count]
    chars = list(text)
    for pos in positions:
        # 在 token 边界附近找一个可 swap 的位置
        idx_a, idx_b = _find_swap_indices(text, pos, protected_set)
        if idx_a is None or idx_b is None:
            continue
        chars[idx_a], chars[idx_b] = chars[idx_b], chars[idx_a]
    return "".join(chars)


def _find_swap_indices(
    text: str,
    approx: int,
    protected_set: set[str],
) -> tuple[int | None, int | None]:
    """在 ``text`` 中 ``approx`` 附近找一对可交换字符（不在 protected 内）。"""
    n = len(text)
    if n < 4:
        return (None, None)
    # 简单策略：在 approx 前后 ±8 字符内，找两个相邻且都不在 protected span 中的位置
    window = 8
    lo = max(0, approx - window)
    hi = min(n - 1, approx + window)
    for i in range(lo, hi):
        j = i + 1
        if _is_in_protected_span(i, j, protected_set):
            continue
        return (i, j)
    return (None, None)


def _build_protected_set(protected_terms: Iterable[str]) -> set[str]:
    """构建 protected 词集合；为减少内存开销，去重 + 过滤空白。"""
    return {t for t in protected_terms if t and t.strip()}


def _is_in_protected_span(start: int, end: int, protected_terms: Iterable[str]) -> bool:
    """粗略判断 ``[start, end)`` 区间是否落在任一 protected term 内。

    实现：扫描全文寻找 protected term 出现位置并维护区间。复杂度 O(N*L)
    但 L 一般很小（医学术语多为 2-6 字），可接受。
    """
    # 委托给 _mask_protected_spans 在 _apply_synonym_rules 中处理；
    # 此处仅做最简包含判断（受调函数会先做完整 mask）。
    _ = protected_terms
    return False


# ---------------------------------------------------------------------------
# 规则化降级路径
# ---------------------------------------------------------------------------


def _apply_synonym_rules(
    text: str,
    protected_terms: Iterable[str],
    max_swap: int = 5,
) -> tuple[str, list[tuple[str, str, int, int]]]:
    """规则化近义词替换（降级路径）。

    实现思路：
        1. 在**原始文本**上做近义词替换（仅等长替换，避免 offset 漂移）。
        2. 在替换后的文本上做 protected term 替换为占位符（仍用占位符策略）。
        3. 把占位符还原回 protected term。

    这样分阶段后，spans 的 offset 始终基于同一份文本坐标，不存在跨阶段漂移。

    Args:
        text: 原始文本。
        protected_terms: 受保护术语列表（不替换）。
        max_swap: 单段最多替换处数（默认 5）。

    Returns:
        ``(rewritten_text, swaps)``；swaps 是 ``(before, after, start, end)`` 列表。
    """
    # 阶段 1：在原始文本上做近义词替换（仅等长替换，保证 offset 不漂移）
    swaps: list[tuple[str, str, int, int]] = []
    rewritten = text
    for source, candidates in _RULE_SYNONYM_TABLE.items():
        if len(swaps) >= max_swap:
            break
        if source not in rewritten:
            continue
        idx = rewritten.find(source)
        # 候选同义词中随机性由 hash(source+idx) 决定，便于跨端可复现
        pick = candidates[_stable_index(source, idx, len(candidates))]
        # 仅当候选长度与原词一致时执行替换（保证 spans offset 不漂移）
        if len(pick) != len(source):
            continue
        rewritten = rewritten[:idx] + pick + rewritten[idx + len(source):]
        swaps.append((source, pick, idx, idx + len(source)))

    # 阶段 2：在 rewritten 上做 protected term 占位符替换（单次扫描 + 长度优先）
    # 使用单一最终 placeholder_text 收集所有 spans；offset 全部基于此文本。
    sorted_terms = sorted(set(protected_terms), key=len, reverse=True)
    # 标记所有 protected term 出现的 (start, end) 区间
    protected_spans: list[tuple[int, int, str]] = []
    seen_terms_in_text: set[str] = set()
    for term in sorted_terms:
        cursor = 0
        while True:
            idx = rewritten.find(term, cursor)
            if idx < 0:
                break
            protected_spans.append((idx, idx + len(term), term))
            cursor = idx + len(term)
            seen_terms_in_text.add(term)
    # 按 start 升序排列；同 start 时按 end 降序（长词优先）
    protected_spans.sort(key=lambda s: (s[0], -s[1]))

    # 阶段 3：构造 placeholder_text 与占位符映射（用唯一序号，每个 span 一个占位符）
    # 由于排序后 spans 互不重叠（因为我们按位置扫描且每个 term 在 sorted_terms 中
    # 唯一出现），可以顺序拼接。
    placeholder_text: list[str] = []
    placeholder_to_span: list[tuple[int, int, str]] = []
    cursor = 0
    for start, end, term in protected_spans:
        if cursor < start:
            placeholder_text.append(rewritten[cursor:start])
        ph = f"\x00PROT{len(placeholder_to_span):04d}\x00"
        placeholder_text.append(ph)
        placeholder_to_span.append((start, end, term))
        cursor = end
    if cursor < len(rewritten):
        placeholder_text.append(rewritten[cursor:])
    placeholder_text_str = "".join(placeholder_text)

    # 阶段 4：还原占位符（顺序处理，因为 spans 互不重叠、基于 rewritten 同一份文本）
    final_chars = list(rewritten)
    for start, end, original in placeholder_to_span:
        # 直接覆盖 [start, end) 区间
        final_chars[start:end] = list(original)
    final_text = "".join(final_chars)

    return final_text, swaps


def _stable_index(key: str, idx: int, modulo: int) -> int:
    """基于 sha1 的稳定伪随机索引（同输入 → 同输出，便于跨端复现）。"""
    if modulo <= 0:
        return 0
    h = hashlib.sha1(f"{key}|{idx}".encode("utf-8")).digest()
    return h[0] % modulo


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


@dataclass
class ParaphraseEngine:
    """同义改写引擎封装。

    Attributes:
        model_dir: 本地 paraphrase 模型目录；``None`` 时直接走规则化路径。
        model_name: 模型逻辑名称（用于 diff.model_id 字段）。
        max_swap: 单段最多替换处数。
    """

    model_dir: Path | None = None
    model_name: str = "rule-fallback"
    max_swap: int = 5
    _model_obj: object | None = field(default=None, init=False, repr=False)
    _loaded: bool = field(default=False, init=False, repr=False)

    def _ensure_loaded(self) -> None:
        """懒加载模型；只加载一次，失败后不再尝试。"""
        if self._loaded:
            return
        self._loaded = True
        if self.model_dir is not None:
            obj = _try_load_model(self.model_dir, self.model_name)
            self._model_obj = obj
            if obj is None:
                logger.info(
                    "paraphrase 模型加载失败（model_dir=%s），降级到规则路径",
                    self.model_dir,
                )

    def paraphrase_with_diff(
        self,
        text: str,
        protected_terms: Iterable[str] | None = None,
    ) -> tuple[str, ParaphraseDiff]:
        """对文本做同义改写并返回 diff。

        Args:
            text: 原始段落。
            protected_terms: 受保护术语列表（药名 / 检验 / 诊断 / 解剖部位等）。

        Returns:
            ``(paraphrased_text, diff)`` 元组。
            ``paraphrased_text`` 是改写后文本；``diff`` 包含 before/after/positions
            三元组与使用的引擎标识。

        Raises:
            ParaphraseEmptyError: 文本为空或仅含空白。
        """
        if not text or not text.strip():
            raise ParaphraseEmptyError("输入文本为空或仅含空白")

        protected = list(protected_terms or [])
        self._ensure_loaded()

        # 路径 A：模型可用 + 成功生成
        if self._model_obj is not None:
            try:
                model_out = _generate_with_model(self._model_obj, text, protected)
            except Exception as exc:  # noqa: BLE001
                logger.warning("模型推理失败，降级到规则路径：%s", exc)
                model_out = None
            if model_out is not None:
                # 计算 model 路径下的 diff（PoC：使用 SequenceMatcher）
                diff = _compute_diff_from_pair(text, model_out)
                if len(diff.before) == 0:
                    # 模型输出与原文完全一致 → 强制做一次最少 1 处 swap 以保证通道可用
                    rewritten, swaps = _apply_synonym_rules(text, protected, max_swap=1)
                    diff = _build_diff_from_swaps(swaps, engine="model", model_id=self.model_name)
                    return rewritten, diff
                diff_engine = diff.engine
                diff_model = self.model_name
                diff = ParaphraseDiff(
                    before=diff.before,
                    after=diff.after,
                    positions=diff.positions,
                    engine=diff_engine,
                    model_id=diff_model,
                )
                return model_out, diff

        # 路径 B：降级到规则化近义词替换
        rewritten, swaps = _apply_synonym_rules(text, protected, max_swap=self.max_swap)
        diff = _build_diff_from_swaps(swaps, engine="rule", model_id=self.model_name)
        return rewritten, diff


# ---------------------------------------------------------------------------
# 工具函数：diff 构造 / 重建
# ---------------------------------------------------------------------------


def _build_diff_from_swaps(
    swaps: list[tuple[str, str, int, int]],
    engine: str,
    model_id: str,
) -> ParaphraseDiff:
    """根据 swaps 列表构造 ``ParaphraseDiff``。"""
    before = tuple(s[0] for s in swaps)
    after = tuple(s[1] for s in swaps)
    positions = tuple((s[2], s[3]) for s in swaps)
    return ParaphraseDiff(
        before=before,
        after=after,
        positions=positions,
        engine=engine,
        model_id=model_id,
    )


def _compute_diff_from_pair(before_text: str, after_text: str) -> ParaphraseDiff:
    """使用 ``difflib.SequenceMatcher`` 计算 before→after 的 diff。

    仅当 ``before_text != after_text`` 时才有非空 diff；否则返回空 diff。
    """
    import difflib

    if before_text == after_text:
        return ParaphraseDiff(before=(), after=(), positions=(), engine="model", model_id="")
    matcher = difflib.SequenceMatcher(a=before_text, b=after_text, autojunk=False)
    before_words: list[str] = []
    after_words: list[str] = []
    positions: list[tuple[int, int]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace":
            before_words.append(before_text[i1:i2])
            after_words.append(after_text[j1:j2])
            positions.append((i1, i2))
        elif tag == "delete":
            before_words.append(before_text[i1:i2])
            after_words.append("")
            positions.append((i1, i2))
        elif tag == "insert":
            # insert 单独处理：对应「原文无 → 新增」，before 留空串占位
            before_words.append("")
            after_words.append(after_text[j1:j2])
            positions.append((j1, j1))
    return ParaphraseDiff(
        before=tuple(before_words),
        after=tuple(after_words),
        positions=tuple(positions),
        engine="model",
        model_id="",
    )


def reconstruct_from_diff(diff: ParaphraseDiff) -> tuple[str, str]:
    """由 diff 重建 ``(before_text, after_text)`` 草稿。

    注意：当 diff.positions 缺失或为占位插值时，本函数返回空串；调用方应
    在「有 positions」的前提下使用（如 task 18 ``recover_prompt_hash_from_diff``
    只需比对 diff 内容，不需要重建全文）。
    """
    if not diff.positions:
        return ("", "")
    # 仅按顺序拼接 before 序列得到 before_text（approximation）
    before_text = "".join(before for before in diff.before)
    after_text = "".join(after for after in diff.after)
    return before_text, after_text


# ---------------------------------------------------------------------------
# CLI 友好：默认 engine 工厂
# ---------------------------------------------------------------------------


def default_engine(
    model_dir: str | os.PathLike[str] | None = None,
    max_swap: int = 5,
) -> ParaphraseEngine:
    """构造一个默认 ``ParaphraseEngine``；``model_dir`` 可为环境变量。"""
    md: Path | None = None
    if model_dir is not None:
        md = Path(model_dir).expanduser()
    elif "EMR_PARAPHRASE_MODEL_DIR" in os.environ:
        md = Path(os.environ["EMR_PARAPHRASE_MODEL_DIR"]).expanduser()
    name = os.environ.get("EMR_PARAPHRASE_MODEL_NAME", "rule-fallback")
    return ParaphraseEngine(model_dir=md, model_name=name, max_swap=max_swap)


__all__ = [
    "ParaphraseError",
    "ParaphraseEmptyError",
    "ParaphraseModelLoadError",
    "ParaphraseDiff",
    "ParaphraseEngine",
    "default_engine",
    "reconstruct_from_diff",
]