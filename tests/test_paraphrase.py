"""tests/test_paraphrase.py — 同义改写（paraphrase）水印模块测试。

覆盖：
    1. 20 段合成 AI 段落 round-trip（多次调用结果稳定 / 引擎标识正确）
    2. protected_terms 100% 不被替换（medical terms 全员保留）
    3. 降级路径可走通（model_dir=None 或不存在 → rule fallback）
    4. 边界：空文本 / 纯空白文本 / 无候选词 / 全是 protected
    5. diff 结构合规（before/after/positions 三元组严格一一对应）
    6. JSON 序列化 round-trip（to_json / from_json）
    7. 同义替换稳定性（hash 索引在相同输入下保持一致）
    8. reconstruct_from_diff 工具函数基础行为
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from emr_ai_watermark.paraphrase import (  # noqa: E402
    ParaphraseDiff,
    ParaphraseEmptyError,
    ParaphraseEngine,
    default_engine,
    reconstruct_from_diff,
)


# ---------------------------------------------------------------------------
# 测试样例：20 段合成 AI 段落（与 data/prompts.jsonl 风格对齐）
# ---------------------------------------------------------------------------

SAMPLE_PARAGRAPHS: list[str] = [
    "患者入院后第3天出现低热，体温波动在37.4–37.8℃之间，咳嗽较前加重。",
    "本次入院后第5日，医师下达长期医嘱，本段仅做药物相互作用提示草稿，未涉及剂量建议。",
    "针对患者正在使用的药物方案，本工具已对照院内药品字典与相互作用表，结果需由临床药师人工确认。",
    "出院时患者一般情况稳定，无明显胸痛及呼吸困难，嘱其继续门诊随访。",
    "目前患者精神可，食欲改善，二便正常，建议继续目前治疗方案并密切观察病情变化。",
    "入院后完善相关检查，结果提示轻度贫血，未发现明显感染征象，继续目前治疗。",
    "该患者既往有高血压病史，本次入院后血压控制情况稳定，无明显波动。",
    "结合患者临床表现及辅助检查结果，综合评估后考虑为社区获得性肺炎。",
    "术后第2日，患者切口愈合情况良好，无红肿渗出，继续给予抗感染治疗并密切观察。",
    "本次住院期间共复查胸部CT平扫2次，结果显示病灶较前有所吸收。",
    "出院前复查血常规及肝肾功能，结果提示各项指标均较前明显好转。",
    "入院后给予吸氧、心电监护，并完善心肌酶谱、肌钙蛋白等相关检查，结果无明显异常。",
    "针对该患者的特殊情况，建议加强营养支持，并密切观察出入量情况。",
    "经积极抗感染、止咳化痰等综合处理后，患者咳嗽症状明显缓解，体温恢复正常。",
    "本次入院重点评估其心功能情况，结合临床表现综合判断，目前心功能稳定。",
    "出院医嘱：注意休息，避免劳累，定期门诊随访，如有不适应及时就诊。",
    "该患者住院期间未出现明显并发症，治疗过程顺利，达到出院标准。",
    "入院后完善胃镜检查，结果提示慢性浅表性胃炎，给予对症处理后症状有所缓解。",
    "针对围术期抗菌药物使用情况，本段仅做合理性提示，不涉及具体用药剂量。",
    "本次随访重点关注血压控制及靶器官损害情况，综合评估后调整治疗方案。",
]

PROTECTED_TERMS: list[str] = [
    # 药名
    "阿莫西林",
    "头孢曲松",
    "二甲双胍",
    "硝苯地平",
    "美托洛尔",
    # 检验项
    "白细胞计数",
    "血红蛋白",
    "C-反应蛋白",
    "肝肾功能",
    "心肌酶谱",
    "肌钙蛋白",
    "血常规",
    # 影像术式
    "胸部CT平扫",
    "MRI增强",
    "胃镜",
    # 诊断
    "社区获得性肺炎",
    "慢性浅表性胃炎",
    "高血压",
    # 解剖 / 单位
    "双肺",
    "37.4–37.8℃",
]


# ---------------------------------------------------------------------------
# 1. 20 段合成 AI 段落 round-trip（多次调用结果稳定 / 引擎标识正确）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", SAMPLE_PARAGRAPHS)
def test_paraphrase_returns_tuple(text: str) -> None:
    """paraphrase_with_diff 应返回 ``(text, ParaphraseDiff)`` 二元组。"""
    engine = default_engine(model_dir=None)
    result = engine.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    assert isinstance(result, tuple) and len(result) == 2
    paraphrased, diff = result
    assert isinstance(paraphrased, str)
    assert isinstance(diff, ParaphraseDiff)
    assert paraphrased  # 非空


@pytest.mark.parametrize("text", SAMPLE_PARAGRAPHS)
def test_paraphrase_engine_id_is_set(text: str) -> None:
    """diff.engine 应为 rule 或 model；diff.model_id 非空。"""
    engine = default_engine(model_dir=None, max_swap=4)
    _, diff = engine.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    assert diff.engine in {"rule", "model"}
    # 默认 model_name = "rule-fallback"（rule 路径下也保留 model_id 便于审计）
    assert diff.model_id == "rule-fallback"


@pytest.mark.parametrize("text", SAMPLE_PARAGRAPHS)
def test_paraphrase_diff_structure(text: str) -> None:
    """diff 三元组严格一一对应（before / after / positions 长度相等）。"""
    engine = default_engine(model_dir=None, max_swap=5)
    _, diff = engine.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    assert len(diff.before) == len(diff.after) == len(diff.positions)


@pytest.mark.parametrize("text", SAMPLE_PARAGRAPHS)
def test_paraphrase_at_least_one_swap_when_candidates_exist(text: str) -> None:
    """当原文含候选词（患者 / 入院 / 提示 / ...）时，diff 应至少含 1 处 swap。"""
    engine = default_engine(model_dir=None, max_swap=5)
    _, diff = engine.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    # 至少有一处候选词 → 至少 1 处 swap；若文本无任何候选词，diff 可为空
    has_candidate = any(kw in text for kw in [
        "患者", "入院", "出院", "目前", "提示", "建议", "考虑",
        "明显", "加重", "缓解", "稳定", "本次", "继续", "密切",
        "观察", "处理", "完善", "复查", "随访", "注意", "情况",
        "出现", "给予", "轻度", "中度", "高度", "调整", "记录",
        "相关", "综合", "上述", "结合", "指导", "评估",
    ])
    if has_candidate:
        assert len(diff.before) >= 1


# ---------------------------------------------------------------------------
# 2. protected_terms 100% 不被替换
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("term", PROTECTED_TERMS)
def test_protected_term_preserved_when_present(term: str) -> None:
    """单 protected term 在改写后文本中应保持原样。

    测试文本包含 PROTECTED_TERMS 中的全部术语（含「血常规」），确保每个 term 在
    原文中存在，再校验改写后保留。
    """
    text = (
        "患者入院后第3天，体温波动37.4–37.8℃，"
        "医嘱开具阿莫西林、头孢曲松、二甲双胍、硝苯地平、美托洛尔等药物，"
        "次日复查血常规、白细胞计数、血红蛋白、C-反应蛋白、肝肾功能、心肌酶谱、肌钙蛋白，"
        "结果提示社区获得性肺炎、慢性浅表性胃炎，"
        "完善胸部CT平扫与MRI增强，并行胃镜检查。"
        "查体：双肺呼吸音粗。既往有高血压病史。"
    )
    # 确保 term 在原文中存在（前置条件）
    assert term in text, f"测试设计错误：{term!r} 不在原文中"
    engine = default_engine(model_dir=None, max_swap=5)
    paraphrased, _ = engine.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    assert term in paraphrased, f"protected term {term!r} 缺失"


def test_protected_terms_full_paragraph() -> None:
    """含多个 protected term 的完整段落：所有术语 100% 保留。"""
    text = (
        "本次入院后给予阿莫西林抗感染治疗，"
        "复查白细胞计数与C-反应蛋白，结果提示社区获得性肺炎，"
        "完善胸部CT平扫与肝肾功能，给予对症处理。"
    )
    engine = default_engine(model_dir=None, max_swap=5)
    paraphrased, _ = engine.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    for term in [
        "阿莫西林", "白细胞计数", "C-反应蛋白",
        "社区获得性肺炎", "胸部CT平扫", "肝肾功能",
    ]:
        assert term in paraphrased, f"protected term {term!r} 缺失"


def test_protected_terms_not_in_diff_before_or_after() -> None:
    """diff 的 before / after 列表中**不**应出现 protected term。"""
    text = (
        "患者入院后完善血常规，结果提示轻度贫血，"
        "医嘱给予阿莫西林口服，继续目前治疗。"
    )
    engine = default_engine(model_dir=None, max_swap=5)
    _, diff = engine.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    protected_set = set(PROTECTED_TERMS)
    for w in diff.before + diff.after:
        assert w not in protected_set, f"diff 中出现 protected term: {w!r}"


# ---------------------------------------------------------------------------
# 3. 降级路径可走通（model_dir=None / 不存在 → rule fallback）
# ---------------------------------------------------------------------------


def test_fallback_path_no_model_dir() -> None:
    """model_dir=None → 强制走规则化路径，diff.engine == "rule"。"""
    engine = ParaphraseEngine(model_dir=None, model_name="rule-fallback")
    text = "患者入院后第3天，医嘱开具相关检查，结果提示轻度贫血。"
    paraphrased, diff = engine.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    assert diff.engine == "rule"
    assert paraphrased
    assert len(diff.before) >= 1


def test_fallback_path_nonexistent_model_dir(tmp_path: Path) -> None:
    """model_dir 指向不存在路径 → 降级到规则化路径。"""
    nonexistent = tmp_path / "no_such_model"
    engine = ParaphraseEngine(model_dir=nonexistent, model_name="x")
    text = "本次入院重点评估其心功能情况，目前稳定。"
    paraphrased, diff = engine.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    assert diff.engine == "rule"
    assert paraphrased


def test_fallback_when_model_returns_same_text(tmp_path: Path) -> None:
    """当 model_dir 存在但无可用模型（空目录） → 降级到规则路径。"""
    empty_dir = tmp_path / "empty_model"
    empty_dir.mkdir()
    engine = ParaphraseEngine(model_dir=empty_dir, model_name="mock")
    text = "患者入院后出现低热，提示轻度感染，给予对症处理。"
    _, diff = engine.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    # 空目录无可加载模型 → 降级到 rule
    assert diff.engine == "rule"


# ---------------------------------------------------------------------------
# 4. 边界
# ---------------------------------------------------------------------------


def test_empty_text_raises() -> None:
    """空文本应抛 ParaphraseEmptyError。"""
    engine = default_engine(model_dir=None)
    with pytest.raises(ParaphraseEmptyError):
        engine.paraphrase_with_diff("", protected_terms=PROTECTED_TERMS)


def test_whitespace_only_text_raises() -> None:
    """仅含空白字符的文本应抛 ParaphraseEmptyError。"""
    engine = default_engine(model_dir=None)
    with pytest.raises(ParaphraseEmptyError):
        engine.paraphrase_with_diff("   \n\t  ", protected_terms=PROTECTED_TERMS)


def test_no_candidates_text_returns_empty_diff() -> None:
    """文本不含任何候选词时，diff 应为空（before=()）。"""
    engine = default_engine(model_dir=None, max_swap=5)
    text = "XYZ abc 123 <EXAMPLE_FOO> ##"  # 无中文候选词
    paraphrased, diff = engine.paraphrase_with_diff(text, protected_terms=[])
    assert paraphrased == text
    assert diff.before == ()
    assert diff.after == ()


def test_all_text_is_protected_returns_unchanged() -> None:
    """若原文全部由 protected term 构成（极端用例），改写后应保持原文不变。"""
    text = "阿莫西林头孢曲松二甲双胍硝苯地平"
    engine = default_engine(model_dir=None, max_swap=5)
    paraphrased, diff = engine.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    assert paraphrased == text
    assert diff.before == ()


def test_max_swap_caps_swap_count() -> None:
    """max_swap=2 时，diff.before 长度应 ≤ 2。"""
    text = (
        "患者入院后第3天出现低热，提示轻度贫血，"
        "建议复查血常规，继续密切观察病情变化。"
    )
    engine = default_engine(model_dir=None, max_swap=2)
    _, diff = engine.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    assert len(diff.before) <= 2


def test_default_max_swap_is_5() -> None:
    """default_engine 默认 max_swap=5。"""
    engine = default_engine(model_dir=None)
    assert engine.max_swap == 5


# ---------------------------------------------------------------------------
# 5. JSON 序列化 round-trip
# ---------------------------------------------------------------------------


def test_diff_to_json_from_json_roundtrip() -> None:
    """ParaphraseDiff.to_json / from_json 应完整保留三元组。"""
    original = ParaphraseDiff(
        before=("患者", "提示"),
        after=("病员", "显示"),
        positions=((0, 2), (10, 12)),
        engine="rule",
        model_id="rule-fallback",
    )
    payload = original.to_json()
    assert payload["before"] == ["患者", "提示"]
    assert payload["after"] == ["病员", "显示"]
    assert payload["positions"] == [[0, 2], [10, 12]]
    assert payload["engine"] == "rule"
    assert payload["model_id"] == "rule-fallback"

    restored = ParaphraseDiff.from_json(payload)
    assert restored.before == original.before
    assert restored.after == original.after
    assert restored.positions == original.positions
    assert restored.engine == original.engine
    assert restored.model_id == original.model_id


def test_diff_from_json_handles_missing_fields() -> None:
    """ParaphraseDiff.from_json 在缺字段时应返回空元组 / 空串。"""
    diff = ParaphraseDiff.from_json({})
    assert diff.before == ()
    assert diff.after == ()
    assert diff.positions == ()
    assert diff.engine == ""
    assert diff.model_id == ""


def test_diff_json_serializable_to_std_json() -> None:
    """to_json 输出应能被标准 json 序列化（便于 audit / 报告）。"""
    engine = default_engine(model_dir=None)
    text = "患者入院后第3天，医嘱完善相关检查，结果提示轻度贫血。"
    _, diff = engine.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    payload = diff.to_json()
    s = json.dumps(payload, ensure_ascii=False)
    restored = json.loads(s)
    assert restored == payload


# ---------------------------------------------------------------------------
# 6. 稳定性（同输入 → 同 swap 选择）
# ---------------------------------------------------------------------------


def test_same_input_same_swap_selection() -> None:
    """相同文本 + 相同 protected → diff.before / after 应完全一致（hash 索引）。"""
    text = "患者入院后第3天，医嘱完善相关检查，结果提示轻度贫血。"
    engine_a = default_engine(model_dir=None, max_swap=5)
    engine_b = default_engine(model_dir=None, max_swap=5)
    _, diff_a = engine_a.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    _, diff_b = engine_b.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    assert diff_a.before == diff_b.before
    assert diff_a.after == diff_b.after
    assert diff_a.positions == diff_b.positions


# ---------------------------------------------------------------------------
# 7. reconstruct_from_diff
# ---------------------------------------------------------------------------


def test_reconstruct_from_diff_empty() -> None:
    """空 diff 应返回 ``("", "")``。"""
    diff = ParaphraseDiff(before=(), after=(), positions=(), engine="rule")
    assert reconstruct_from_diff(diff) == ("", "")


def test_reconstruct_from_diff_basic() -> None:
    """基础 diff 重建 before / after 草稿。"""
    diff = ParaphraseDiff(
        before=("患者", "提示"),
        after=("病员", "显示"),
        positions=((0, 2), (5, 7)),
        engine="rule",
    )
    before, after = reconstruct_from_diff(diff)
    assert before == "患者提示"
    assert after == "病员显示"


# ---------------------------------------------------------------------------
# 8. 工厂与构造
# ---------------------------------------------------------------------------


def test_default_engine_with_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    """EMR_PARAPHRASE_MODEL_DIR 环境变量被 default_engine 读取。"""
    monkeypatch.setenv("EMR_PARAPHRASE_MODEL_DIR", "/tmp/nonexistent_model")
    engine = default_engine()
    # 仅验证 model_dir 被设置（路径可不存在，降级后不影响功能）
    assert engine.model_dir is not None
    assert str(engine.model_dir) == "/tmp/nonexistent_model"


def test_default_engine_with_explicit_model_dir(tmp_path: Path) -> None:
    """default_engine 显式传入 model_dir。"""
    engine = default_engine(model_dir=tmp_path)
    assert engine.model_dir == tmp_path


def test_engine_paraphrase_text_differs_from_input() -> None:
    """改写后文本与原文应存在差异（前提：原文含候选词）。"""
    engine = default_engine(model_dir=None, max_swap=5)
    text = "患者入院后第3天，医嘱完善相关检查，结果提示轻度贫血，建议继续观察。"
    paraphrased, diff = engine.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    assert paraphrased != text
    assert len(diff.before) >= 1


def test_engine_handles_unicode_punctuation() -> None:
    """含全角标点的段落应正常处理。"""
    text = "患者：入院后第3天（生命体征平稳），完善相关检查；结果提示轻度贫血。"
    engine = default_engine(model_dir=None, max_swap=3)
    paraphrased, diff = engine.paraphrase_with_diff(text, protected_terms=PROTECTED_TERMS)
    assert paraphrased
    assert isinstance(diff, ParaphraseDiff)


def test_engine_long_paragraph() -> None:
    """长段落（> 200 字）应正常处理。"""
    long_text = (
        "患者入院后第3天出现低热，体温波动在37.4–37.8℃之间，"
        "咳嗽较前加重，咳少量白黏痰，无明显胸痛及呼吸困难。"
        "查体：双肺呼吸音粗，未闻及明显干湿啰音。"
        "医嘱完善血常规、C-反应蛋白、肝肾功能、心肌酶谱、肌钙蛋白等检查，"
        "给予抗感染、止咳化痰等综合处理。"
        "建议密切观察病情变化，注意出入量情况，"
        "继续目前治疗方案并定期复查相关指标。"
        "经积极处理后，患者症状明显缓解，体温恢复正常，"
        "嘱其出院后注意休息，避免劳累，定期门诊随访，如有不适应及时就诊。"
    )
    engine = default_engine(model_dir=None, max_swap=5)
    paraphrased, diff = engine.paraphrase_with_diff(long_text, protected_terms=PROTECTED_TERMS)
    assert paraphrased
    assert len(paraphrased) > 100  # 长段落保留长度
    # 所有 protected 应保留
    for term in ["白细胞计数", "C-反应蛋白", "肝肾功能", "心肌酶谱", "肌钙蛋白", "双肺"]:
        if term in long_text:
            assert term in paraphrased