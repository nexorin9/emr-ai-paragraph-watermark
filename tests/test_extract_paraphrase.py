"""M4 · 同义改写通道独立提取器（extract_paraphrase.py）测试套件。

覆盖矩阵（与 task 24 spec 对齐）：

1. **happy-path 命中** —— query_text 词集中所有 ``after`` 词均在 → 命中
   → ``verdict=YELLOW`` / ``fallback_path=PARAPHRASE_ONLY`` /
   ``paraphrase_extracted=True`` / ``zwc_extracted=False``。

2. **未命中（sim < 0.85）** —— query_text 词集中 ``after`` 词覆盖率不足 →
   ``verdict=UNKNOWN`` / ``fallback_path=PARAPHRASE_ONLY`` /
   ``paraphrase_extracted=False`` / ``matched_*=None``
   （**fallback_path 仍为 PARAPHRASE_ONLY 表达「通道尝试但未命中」**，
   严禁冒充通过）。

3. **边界 sim = 0.84 / 0.85 / 0.86** —— 通过控制 ``after`` 词数 (N=25 / 20 /
   50) 与 query 中含 ``after`` 词数 (M=21 / 17 / 43) 精确构造 after-recall
   值；0.84 → UNKNOWN；0.85 → YELLOW（恰好命中）；0.86 → YELLOW。

4. **NO_REGISTRY 路径** —— registry=None → ``verdict=UNKNOWN`` /
   ``fallback_path=PARAPHRASE_ONLY``。

5. **NO_DIFF_CANDIDATES 路径** —— registry 无 diff 候选 →
   ``verdict=UNKNOWN`` / ``fallback_path=PARAPHRASE_ONLY``。

6. **EMPTY_QUERY 路径** —— 空字符串 / 纯空白 / 纯标点 →
   ``verdict=UNKNOWN`` / ``fallback_path=PARAPHRASE_ONLY``。

7. **output_mode 差异** —— ``"verbose"`` vs ``"minimal"`` 仅影响 ``notes``。

8. **参数校验** —— 非法 ``similarity_threshold`` / 非法 ``output_mode`` /
   非 str 入参。

9. **fallback_path 一致性** —— 无论命中 / 未命中 / 各种失败模式，
   ``fallback_path`` 始终为 ``PARAPHRASE_ONLY``。

10. **signature_valid 一致性** —— 本模块不验签，``signature_valid=None``。

11. **tokenize / candidate_word_set / compute_query_similarity 单元测试** —— 边界
    值、空集、标点切分、中英混合。

12. **与 embed.py 的 round-trip** —— embed → register_diff_candidate →
    extract_paraphrase_only → 命中（与 task 23 happy-path 对称）。

13. **反拟真纪律** —— 全部 prompt_hash 64 字符小写 hex；patient_id / 住院号
    全部用 ``<EXAMPLE_*>`` 占位。

参数化策略：边界 sim = 0.84 / 0.85 / 0.86 通过 ``_build_after_only_diff``
构造 after-only diff（``before=()``，``after=N`` 词），query 是 ``after`` 的
真子集：

    21 / 25 = 0.84  → UNKNOWN（< 0.85）
    17 / 20 = 0.85  → YELLOW（≥ 0.85）
    43 / 50 = 0.86  → YELLOW
"""

from __future__ import annotations

import pytest

from emr_ai_watermark.embed import (
    FallbackPath,
    ParagraphMeta,
    embed_paragraph,
)
from emr_ai_watermark.extract import Verdict
from emr_ai_watermark.extract_paraphrase import (
    InvalidThresholdError,
    ParaphraseExtractError,
    ParaphraseExtractErrorKind,
    candidate_after_set,
    candidate_word_set,
    compute_query_similarity,
    extract_paraphrase_only,
    tokenize_query,
)
from emr_ai_watermark.paraphrase import ParaphraseDiff
from emr_ai_watermark.registry import PromptRegistry, RegistryEntry


# ---------------------------------------------------------------------------
# Fixtures & 工具
# ---------------------------------------------------------------------------


# 三个 agent 的 prompt_hash 占位（64 字符小写 hex）
_PROMPT_A = "9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e"
_PROMPT_B = "1a2b3c4d5e6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e8f"
_PROMPT_C = "5e6f7081928374a5b6c7d8e9f0a1b2c3d4e5f6071829a4b5c6d7e8f9a0b1c2d3"


def _make_entry(agent_id: str, prompt_hash: str) -> RegistryEntry:
    """构造最小可用的 ``RegistryEntry``。"""
    return RegistryEntry(
        agent_id=agent_id,
        role="合理用药审查",
        department="药学部",
        prompt_version="1.0.0",
        prompt_hash=prompt_hash,
        training_cutoff_month="2026-04",
        model_family="internal-qc-llm",
        notes="<EXAMPLE_NOTE>",
    )


def _make_registry(entries_data: dict[str, str]) -> PromptRegistry:
    """从 ``{agent_id: prompt_hash}`` 构造 PromptRegistry。"""
    entries = {
        agent_id: _make_entry(agent_id, prompt_hash)
        for agent_id, prompt_hash in entries_data.items()
    }
    return PromptRegistry(_entries=entries)


def _register_diff(
    registry: PromptRegistry,
    agent_id: str,
    diff: ParaphraseDiff,
) -> None:
    """注册 diff 候选到指定 agent。"""
    registry.register_diff_candidate(agent_id, diff)


def _build_after_only_diff(n: int, prefix: str = "w") -> ParaphraseDiff:
    """构造 after-only diff（``before=()``，``after=N`` 词）。

    词列表 = ``[f"{prefix}01", f"{prefix}02", ..., f"{prefix}{N:02d}"]``。
    专门用于本模块的 after-recall 边界测试：query 是 after 的真子集时
    after-recall = n_query / n_after。
    """
    words = tuple(f"{prefix}{i:02d}" for i in range(1, n + 1))
    return ParaphraseDiff(
        before=(),
        after=words,
        positions=tuple((i, i + 1) for i in range(n)),
        engine="rule",
        model_id="rule-fallback",
    )


# ---------------------------------------------------------------------------
# 1. happy-path 命中
# ---------------------------------------------------------------------------


def test_extract_paraphrase_only_happy_path_hits() -> None:
    """happy-path：query_text 包含所有 after 词 → after-recall=1.0 → 命中。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    diff = _build_after_only_diff(10, prefix="rug")
    _register_diff(registry, "agent-rug-check-v1.7", diff)

    # query 包含所有 10 个 after 词 + 一些额外词 → after-recall = 10/10 = 1.0
    query_text = "rug01 rug02 rug03 rug04 rug05 rug06 rug07 rug08 rug09 rug10 extra"

    result = extract_paraphrase_only(query_text, registry=registry)

    assert result.paraphrase_extracted is True
    assert result.zwc_extracted is False
    assert result.fallback_path == FallbackPath.PARAPHRASE_ONLY
    assert result.verdict == Verdict.YELLOW
    assert result.matched_agent_id == "agent-rug-check-v1.7"
    assert result.matched_prompt_hash == _PROMPT_A
    assert result.matched_created_at is None  # paraphrase 通道不携带月份


def test_extract_paraphrase_only_signature_valid_is_none() -> None:
    """paraphrase 通道不验签 → ``signature_valid=None``。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(10, prefix="rug"),
    )
    result = extract_paraphrase_only("rug01 rug02 rug03 rug04 rug05", registry=registry)
    assert result.signature_valid is None


# ---------------------------------------------------------------------------
# 2. 未命中（sim < 0.85）
# ---------------------------------------------------------------------------


def test_extract_paraphrase_only_no_overlap_returns_unknown() -> None:
    """query_text 与 after 词集无任何重叠 → UNKNOWN。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(10, prefix="rug"),
    )

    # query 完全由不同词组成
    query_text = "完全不同的内容 不含任何候选词"

    result = extract_paraphrase_only(query_text, registry=registry)
    assert result.paraphrase_extracted is False
    assert result.fallback_path == FallbackPath.PARAPHRASE_ONLY
    assert result.verdict == Verdict.UNKNOWN
    assert result.matched_agent_id is None
    assert result.matched_prompt_hash is None


def test_extract_paraphrase_only_partial_overlap_below_threshold() -> None:
    """部分 after 词被 query 覆盖但 < 0.85 → UNKNOWN。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(20, prefix="rug"),
    )

    # query 中只有 5 个 after 词（out of 20） → after-recall = 5/20 = 0.25
    rug_words = " ".join(f"rug{i:02d}" for i in range(1, 6))
    other_words = " ".join(f"other{i:02d}" for i in range(1, 21))
    query_text = f"{rug_words} {other_words}"

    result = extract_paraphrase_only(query_text, registry=registry)
    assert result.paraphrase_extracted is False
    assert result.verdict == Verdict.UNKNOWN


# ---------------------------------------------------------------------------
# 3. 边界 sim = 0.84 / 0.85 / 0.86
# ---------------------------------------------------------------------------


def test_extract_paraphrase_only_boundary_0_84_returns_unknown() -> None:
    """边界 sim = 21/25 = 0.84 < 0.85 → UNKNOWN（未命中）。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(25, prefix="rug"),
    )

    # query 是 after 的真子集：21 个 rug* 词
    query_words = " ".join(f"rug{i:02d}" for i in range(1, 22))
    # after ∩ query = 21, after = 25, after-recall = 21/25 = 0.84
    result = extract_paraphrase_only(query_words, registry=registry)
    assert result.paraphrase_extracted is False
    assert result.fallback_path == FallbackPath.PARAPHRASE_ONLY
    assert result.verdict == Verdict.UNKNOWN
    assert result.matched_agent_id is None


def test_extract_paraphrase_only_boundary_0_85_hits() -> None:
    """边界 sim = 17/20 = 0.85 ≥ 0.85 → YELLOW（命中）。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(20, prefix="rug"),
    )

    # query 是 after 的真子集：17 个 rug* 词
    query_words = " ".join(f"rug{i:02d}" for i in range(1, 18))
    # after ∩ query = 17, after = 20, after-recall = 17/20 = 0.85
    result = extract_paraphrase_only(query_words, registry=registry)
    assert result.paraphrase_extracted is True
    assert result.fallback_path == FallbackPath.PARAPHRASE_ONLY
    assert result.verdict == Verdict.YELLOW
    assert result.matched_agent_id == "agent-rug-check-v1.7"


def test_extract_paraphrase_only_boundary_0_86_hits() -> None:
    """边界 sim = 43/50 = 0.86 ≥ 0.85 → YELLOW（命中）。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(50, prefix="rug"),
    )

    # query 是 after 的真子集：43 个 rug* 词
    query_words = " ".join(f"rug{i:02d}" for i in range(1, 44))
    # after ∩ query = 43, after = 50, after-recall = 43/50 = 0.86
    result = extract_paraphrase_only(query_words, registry=registry)
    assert result.paraphrase_extracted is True
    assert result.verdict == Verdict.YELLOW


@pytest.mark.parametrize(
    "n_after, n_query, expected_hit, label",
    [
        (20, 17, True, "sim=0.85"),
        (25, 21, False, "sim=0.84"),
        (50, 43, True, "sim=0.86"),
        (10, 9, True, "sim=0.90"),
        (10, 8, False, "sim=0.80<0.85"),
    ],
)
def test_extract_paraphrase_only_boundary_matrix(
    n_after: int,
    n_query: int,
    expected_hit: bool,
    label: str,
) -> None:
    """参数化 after-recall 边界矩阵。

    对每个 ``(n_after, n_query)``，构造 after-only diff + 长度为 n_query
    的 rug* 子集 query，after-recall = n_query / n_after。
    """
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(n_after, prefix="rug"),
    )
    query_words = " ".join(f"rug{i:02d}" for i in range(1, n_query + 1))

    sim = compute_query_similarity(
        query_words,
        _build_after_only_diff(n_after, prefix="rug"),
    )
    expected_sim = n_query / n_after
    assert abs(sim - expected_sim) < 1e-9, f"{label}: sim {sim} != {expected_sim}"

    result = extract_paraphrase_only(query_words, registry=registry)
    if expected_hit:
        assert result.verdict == Verdict.YELLOW, f"{label}: 期望 YELLOW"
        assert result.paraphrase_extracted is True
    else:
        assert result.verdict == Verdict.UNKNOWN, f"{label}: 期望 UNKNOWN"
        assert result.paraphrase_extracted is False


# ---------------------------------------------------------------------------
# 4. NO_REGISTRY 路径
# ---------------------------------------------------------------------------


def test_extract_paraphrase_only_no_registry_returns_unknown() -> None:
    """registry=None → UNKNOWN / PARAPHRASE_ONLY / matched_*=None。"""
    result = extract_paraphrase_only("任意文本", registry=None)
    assert result.zwc_extracted is False
    assert result.paraphrase_extracted is False
    assert result.fallback_path == FallbackPath.PARAPHRASE_ONLY
    assert result.verdict == Verdict.UNKNOWN
    assert result.matched_agent_id is None
    assert result.matched_prompt_hash is None
    assert result.matched_created_at is None


def test_extract_paraphrase_only_no_registry_notes_include_reason() -> None:
    """NO_REGISTRY 在 notes 中明示原因。"""
    result = extract_paraphrase_only("任意文本", registry=None)
    joined = "; ".join(result.notes)
    assert "registry" in joined.lower()


# ---------------------------------------------------------------------------
# 5. NO_DIFF_CANDIDATES 路径
# ---------------------------------------------------------------------------


def test_extract_paraphrase_only_no_diff_candidates_returns_unknown() -> None:
    """registry 中无 diff 候选 → UNKNOWN / PARAPHRASE_ONLY。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    # 不注册任何 diff 候选
    result = extract_paraphrase_only("任意文本", registry=registry)
    assert result.paraphrase_extracted is False
    assert result.fallback_path == FallbackPath.PARAPHRASE_ONLY
    assert result.verdict == Verdict.UNKNOWN
    assert result.matched_agent_id is None
    joined = "; ".join(result.notes)
    assert "no_diff_candidates" in joined.lower() or "candidate" in joined.lower()


# ---------------------------------------------------------------------------
# 6. EMPTY_QUERY 路径
# ---------------------------------------------------------------------------


def test_extract_paraphrase_only_empty_string_returns_unknown() -> None:
    """空字符串 → UNKNOWN。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(10, prefix="rug"),
    )
    result = extract_paraphrase_only("", registry=registry)
    assert result.fallback_path == FallbackPath.PARAPHRASE_ONLY
    assert result.verdict == Verdict.UNKNOWN


def test_extract_paraphrase_only_whitespace_only_returns_unknown() -> None:
    """纯空白字符串 → UNKNOWN。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(10, prefix="rug"),
    )
    result = extract_paraphrase_only("   \t\n  ", registry=registry)
    assert result.fallback_path == FallbackPath.PARAPHRASE_ONLY
    assert result.verdict == Verdict.UNKNOWN


def test_extract_paraphrase_only_punctuation_only_returns_unknown() -> None:
    """纯标点字符串 → tokenize 后空集 → UNKNOWN。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(10, prefix="rug"),
    )
    result = extract_paraphrase_only("！！！？？？……", registry=registry)
    assert result.fallback_path == FallbackPath.PARAPHRASE_ONLY
    assert result.verdict == Verdict.UNKNOWN


# ---------------------------------------------------------------------------
# 7. output_mode 差异
# ---------------------------------------------------------------------------


def test_extract_paraphrase_only_verbose_mode_notes_detailed() -> None:
    """verbose 模式 notes 包含「matched agent_id=…」详细字段。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(10, prefix="rug"),
    )
    query = "rug01 rug02 rug03 rug04 rug05 rug06 rug07 rug08 rug09 rug10"
    result = extract_paraphrase_only(
        query, registry=registry, output_mode="verbose"
    )
    joined = "; ".join(result.notes)
    assert "matched" in joined
    assert "agent_id" in joined
    assert "agent-rug-check-v1.7" in joined
    assert "similarity" in joined


def test_extract_paraphrase_only_minimal_mode_notes_shorter() -> None:
    """minimal 模式 notes 简化。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(10, prefix="rug"),
    )
    query = "rug01 rug02 rug03 rug04 rug05 rug06 rug07 rug08 rug09 rug10"
    verbose = extract_paraphrase_only(query, registry=registry, output_mode="verbose")
    minimal = extract_paraphrase_only(query, registry=registry, output_mode="minimal")
    assert len(minimal.notes) <= len(verbose.notes)
    joined_min = "; ".join(minimal.notes)
    assert "matched" in joined_min


# ---------------------------------------------------------------------------
# 8. 参数校验
# ---------------------------------------------------------------------------


def test_extract_paraphrase_only_invalid_output_mode_raises() -> None:
    """非法 output_mode → ValueError。"""
    with pytest.raises(ValueError) as exc_info:
        extract_paraphrase_only("x", registry=None, output_mode="bogus")
    assert "output_mode" in str(exc_info.value)


def test_extract_paraphrase_only_threshold_too_high_raises() -> None:
    """threshold > 1.0 → InvalidThresholdError。"""
    with pytest.raises(InvalidThresholdError):
        extract_paraphrase_only("x", registry=None, similarity_threshold=1.5)


def test_extract_paraphrase_only_threshold_negative_raises() -> None:
    """threshold < 0.0 → InvalidThresholdError。"""
    with pytest.raises(InvalidThresholdError):
        extract_paraphrase_only("x", registry=None, similarity_threshold=-0.1)


def test_extract_paraphrase_only_non_str_input_raises_typeerror() -> None:
    """非 str 入参 → TypeError。"""
    with pytest.raises(TypeError):
        extract_paraphrase_only(b"bytes-not-str", registry=None)  # type: ignore[arg-type]


def test_extract_paraphrase_only_threshold_zero_allowed() -> None:
    """threshold=0.0 是合法边界：任何 sim >= 0 都会命中。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(10, prefix="rug"),
    )
    result = extract_paraphrase_only(
        "rug01", registry=registry, similarity_threshold=0.0
    )
    assert result.verdict == Verdict.YELLOW


def test_extract_paraphrase_only_threshold_one_allows_exact_match() -> None:
    """threshold=1.0 仅允许完全匹配（query 词集 ⊇ after 词集）。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(5, prefix="rug"),
    )
    # 包含全部 5 个 after 词 + 1 个非 after 词 → after-recall = 5/5 = 1.0
    query_full = "rug01 rug02 rug03 rug04 rug05 extra"
    result_full = extract_paraphrase_only(
        query_full, registry=registry, similarity_threshold=1.0
    )
    assert result_full.verdict == Verdict.YELLOW

    # 缺 1 个 after 词 → after-recall = 4/5 = 0.8 < 1.0
    query_partial = "rug01 rug02 rug03 rug04 extra"
    result_partial = extract_paraphrase_only(
        query_partial, registry=registry, similarity_threshold=1.0
    )
    assert result_partial.verdict == Verdict.UNKNOWN


# ---------------------------------------------------------------------------
# 9. fallback_path 一致性
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scenario, query_text",
    [
        ("happy", "rug01 rug02 rug03 rug04 rug05 rug06 rug07 rug08 rug09 rug10"),
        ("miss", "完全不同 无任何匹配词"),
        ("empty", ""),
        ("whitespace", "   "),
    ],
)
def test_extract_paraphrase_only_fallback_path_always_para_only(
    scenario: str,
    query_text: str,
) -> None:
    """任何场景下 ``fallback_path`` 始终为 ``PARAPHRASE_ONLY``（单通道切片约定）。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(10, prefix="rug"),
    )
    result = extract_paraphrase_only(query_text, registry=registry)
    assert result.fallback_path == FallbackPath.PARAPHRASE_ONLY, (
        f"scenario={scenario} fallback_path={result.fallback_path}"
    )


# ---------------------------------------------------------------------------
# 10. tokenize / candidate_word_set / compute_query_similarity 单元测试
# ---------------------------------------------------------------------------


def test_tokenize_query_chinese() -> None:
    """中文字符分词：character-level（每个汉字 = 1 token）。"""
    tokens = tokenize_query("患者入院")
    assert "患" in tokens
    assert "者" in tokens
    assert "入" in tokens
    assert "院" in tokens
    # 不应出现合并 token
    assert "患者入院" not in tokens
    assert "患者" not in tokens


def test_tokenize_query_ascii() -> None:
    """ASCII 字符分词：连续字母 / 数字 → 1 token。"""
    tokens = tokenize_query("agent-rug-check v1.7")
    assert "agent" in tokens
    assert "rug" in tokens
    assert "check" in tokens
    assert "v1" in tokens
    assert "7" in tokens


def test_tokenize_query_mixed() -> None:
    """中英 / 数字混合分词：中文 character-level + ASCII 整体。"""
    tokens = tokenize_query("agent rug01 患者 7天 体温37.4")
    assert "agent" in tokens
    assert "rug01" in tokens
    # 患者 → 患, 者
    assert "患" in tokens
    assert "者" in tokens
    # 体温37.4 → 体, 温, 37, 4
    assert "体" in tokens
    assert "温" in tokens
    assert "37" in tokens
    assert "4" in tokens


def test_tokenize_query_punctuation_split() -> None:
    """标点 / 空白切分。"""
    tokens = tokenize_query("hello, world! 你好，世界？")
    assert "hello" in tokens
    assert "world" in tokens
    # 你好 → 你, 好
    assert "你" in tokens
    assert "好" in tokens
    # 世界 → 世, 界
    assert "世" in tokens
    assert "界" in tokens
    # 标点不在词集
    assert "," not in tokens
    assert "!" not in tokens


def test_tokenize_query_empty() -> None:
    """空 / None / 纯标点 → 空集。"""
    assert tokenize_query("") == set()
    assert tokenize_query("!!!") == set()
    assert tokenize_query("   ") == set()


def test_candidate_word_set_basic() -> None:
    """candidate 词集 = before ∪ after。"""
    diff = ParaphraseDiff(
        before=("患者", "目前"),
        after=("病员", "现阶段"),
        positions=((0, 2), (3, 5), (6, 8), (9, 12)),
        engine="rule",
        model_id="rule-fallback",
    )
    words = candidate_word_set(diff)
    assert words == {"患者", "目前", "病员", "现阶段"}


def test_candidate_after_set_only_after() -> None:
    """candidate_after_set 仅取 after 词（character-level 中文分词后）。"""
    diff = ParaphraseDiff(
        before=("患者", "目前"),
        after=("病员", "现阶段"),
        positions=((0, 2), (3, 5), (6, 8), (9, 12)),
        engine="rule",
        model_id="rule-fallback",
    )
    after = candidate_after_set(diff)
    # 中文 2-char 词被 character-level 分词：病员 → 病, 员；现阶段 → 现, 阶, 段
    assert after == {"病", "员", "现", "阶", "段"}
    # 不应包含 before
    assert "患者" not in after
    assert "目前" not in after
    assert "患" not in after
    assert "者" not in after


def test_candidate_word_set_empty_strings_filtered() -> None:
    """空串被过滤（不计入词集）。"""
    diff = ParaphraseDiff(
        before=("患者", ""),
        after=("", "病员"),
        positions=(),
        engine="rule",
        model_id="",
    )
    words = candidate_word_set(diff)
    assert words == {"患者", "病员"}
    assert "" not in words


def test_candidate_word_set_empty_diff() -> None:
    """空 diff → 空词集。"""
    diff = ParaphraseDiff(before=(), after=(), positions=(), engine="rule")
    assert candidate_word_set(diff) == set()
    assert candidate_after_set(diff) == set()


def test_compute_query_similarity_identical() -> None:
    """完全相同词集 → sim=1.0（query 词集 ⊇ after 词集）。"""
    diff = _build_after_only_diff(10, prefix="rug")
    query = "rug01 rug02 rug03 rug04 rug05 rug06 rug07 rug08 rug09 rug10"
    assert compute_query_similarity(query, diff) == pytest.approx(1.0)


def test_compute_query_similarity_no_overlap() -> None:
    """无重叠 → sim=0.0。"""
    diff = _build_after_only_diff(10, prefix="rug")
    assert compute_query_similarity("完全不同内容", diff) == 0.0


def test_compute_query_similarity_empty_query() -> None:
    """空 query → sim=0.0。"""
    diff = _build_after_only_diff(10, prefix="rug")
    assert compute_query_similarity("", diff) == 0.0


def test_compute_query_similarity_empty_candidate() -> None:
    """空 candidate（after 为空） → sim=0.0。"""
    diff = ParaphraseDiff(before=(), after=(), positions=(), engine="rule")
    assert compute_query_similarity("任意内容", diff) == 0.0


def test_compute_query_similarity_jaccard_exact_0_85() -> None:
    """精确 after-recall = 17/20 = 0.85。"""
    diff = _build_after_only_diff(20, prefix="rug")
    query_words = " ".join(f"rug{i:02d}" for i in range(1, 18))
    sim = compute_query_similarity(query_words, diff)
    assert sim == pytest.approx(0.85, abs=1e-9)


# ---------------------------------------------------------------------------
# 11. 多候选时按最高相似度选第一个
# ---------------------------------------------------------------------------


def test_extract_paraphrase_only_picks_highest_similarity() -> None:
    """多候选时按最高 sim 选第一个（且仅一个候选有 overlap）。"""
    registry = _make_registry(
        {
            "agent-rug-check-v1.7": _PROMPT_A,
            "agent-antibiotic-v0.9": _PROMPT_B,
        }
    )
    # 两个候选：rug 完全 overlap，anti 完全不 overlap
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(10, prefix="rug"),
    )
    _register_diff(
        registry,
        "agent-antibiotic-v0.9",
        _build_after_only_diff(10, prefix="anti"),
    )
    query = "rug01 rug02 rug03 rug04 rug05 rug06 rug07 rug08 rug09 rug10"
    result = extract_paraphrase_only(query, registry=registry)
    assert result.matched_agent_id == "agent-rug-check-v1.7"
    assert result.matched_prompt_hash == _PROMPT_A


# ---------------------------------------------------------------------------
# 12. 与 embed.py 的 round-trip（与 task 23 对称）
# ---------------------------------------------------------------------------


def _make_meta(
    agent_id: str = "agent-rug-check-v1.7",
    prompt_hash: str = _PROMPT_A,
    paragraph_id: str = "para-001",
    text: str | None = None,
) -> ParagraphMeta:
    if text is None:
        text = (
            "患者入院后第3天出现低热，体温波动在37.4–37.8℃之间，"
            "咳嗽较前加重，咳少量白黏痰。"
        )
    return ParagraphMeta(
        paragraph_id=paragraph_id,
        text=text,
        agent_id=agent_id,
        prompt_hash=prompt_hash,
        hospital_id="H-<EXAMPLE_HOSPITAL>",
        created_at="2026-04-12T09:18:33+08:00",
    )


def test_extract_paraphrase_only_embed_round_trip_hits() -> None:
    """完整 round-trip：embed → register_diff → extract_paraphrase_only → 命中。

    关键点：embed 后文本中含全部 ``after`` 词 → after-recall = 1.0 →
    YELLOW 命中。
    """
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    meta = _make_meta()
    embedded = embed_paragraph(meta)
    # 把 embed 产生的 diff 注册到 registry（与生产路径一致）
    _register_diff(registry, meta.agent_id, embedded.paraphrase_diff)

    result = extract_paraphrase_only(
        embedded.signed_text,
        registry=registry,
        paragraph_id=meta.paragraph_id,
    )
    assert result.paraphrase_extracted is True
    assert result.zwc_extracted is False
    assert result.fallback_path == FallbackPath.PARAPHRASE_ONLY
    assert result.verdict == Verdict.YELLOW
    assert result.matched_agent_id == meta.agent_id
    assert result.matched_prompt_hash == meta.prompt_hash
    assert result.paragraph_id == meta.paragraph_id


def test_extract_paraphrase_only_embed_round_trip_5_paragraphs() -> None:
    """5 段独立 round-trip：全部命中。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    for i in range(5):
        meta = _make_meta(paragraph_id=f"para-{i:04d}")
        embedded = embed_paragraph(meta)
        _register_diff(registry, meta.agent_id, embedded.paraphrase_diff)
        result = extract_paraphrase_only(
            embedded.signed_text,
            registry=registry,
            paragraph_id=meta.paragraph_id,
        )
        assert result.matched_agent_id == meta.agent_id, f"para-{i:04d} miss"
        assert result.paragraph_id == f"para-{i:04d}"


# ---------------------------------------------------------------------------
# 13. 异常 / 枚举契约
# ---------------------------------------------------------------------------


def test_paraphrase_extract_exception_hierarchy() -> None:
    """异常继承层级正确。"""
    assert issubclass(InvalidThresholdError, ParaphraseExtractError)
    assert issubclass(ParaphraseExtractError, Exception)


def test_paraphrase_extract_error_kind_enum_values() -> None:
    """``ParaphraseExtractErrorKind`` 枚举值与 docstring 一致。"""
    assert ParaphraseExtractErrorKind.NO_REGISTRY.value == "no_registry"
    assert ParaphraseExtractErrorKind.EMPTY_QUERY.value == "empty_query"
    assert ParaphraseExtractErrorKind.NO_DIFF_CANDIDATES.value == "no_diff_candidates"
    assert ParaphraseExtractErrorKind.ALL_BELOW_THRESHOLD.value == "all_below_threshold"


# ---------------------------------------------------------------------------
# 14. 「不冒充通过」硬约束
# ---------------------------------------------------------------------------


def test_extract_paraphrase_only_unmatched_clears_matched_fields() -> None:
    """未命中 → ``matched_*`` 字段强制 None（严禁冒充通过）。"""
    registry = _make_registry({"agent-rug-check-v1.7": _PROMPT_A})
    _register_diff(
        registry,
        "agent-rug-check-v1.7",
        _build_after_only_diff(20, prefix="rug"),
    )
    # query 只有 5 个 after 词（out of 20） → after-recall = 0.25 < 0.85
    query = "rug01 rug02 rug03 rug04 rug05 " + " ".join(
        f"other{i:02d}" for i in range(1, 21)
    )
    result = extract_paraphrase_only(query, registry=registry)
    assert result.verdict == Verdict.UNKNOWN
    assert result.matched_agent_id is None
    assert result.matched_prompt_hash is None
    assert result.matched_created_at is None
    # fallback_path 仍为 PARAPHRASE_ONLY（通道尝试但未命中）
    assert result.fallback_path == FallbackPath.PARAPHRASE_ONLY
