"""脱敏病程样例 + 200 段合成 AI 段落 + Prompt/Agent 注册表种子 · 数据完整性 sanity 测试

覆盖：
  1. data/registry.yaml 字段完整性 + agent_id 唯一 + prompt_hash SM3-hex 长度
  2. data/prompts.jsonl 200 段、字段完整、paragraph_id 唯一、agent_id 在 registry 中
  3. mock_emr/cases/case_0[1-5].yaml 5 份病程、字段完整、占位符一致
  4. 反拟真纪律：无具体住院号 / 真实风格批号 / 身份证 / 真实日期组合混入
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest
import yaml

from tests.fixtures import DATA_DIR, MOCK_EMR_DIR, data_path, mock_case_path

REGISTRY_PATH = data_path("registry.yaml")
PROMPTS_PATH = data_path("prompts.jsonl")

CASE_FILES = [f"case_0{i}.yaml" for i in range(1, 6)]

# 反拟真纪律：禁用的真实风格敏感组合片段（任一出现即失败）
FORBIDDEN_PATTERNS = [
    # 真实身份证号格式（18 位，最后一位可能为 X）
    (re.compile(r"\b\d{17}[\dXx]\b"), "real-style_id_card_18d"),
    # 真实手机号格式（11 位，1[3-9] 开头）
    (re.compile(r"\b1[3-9]\d{9}\b"), "real-style_mobile_11d"),
    # 真实风格批号（如 B20240115-003）— 紧邻字母+日期+序号
    (re.compile(r"\bB\d{8}-\d{3}\b"), "real-style_batch_no"),
    # 真实效期 YYYY/MM/DD 或 YYYY-MM-DD 且紧邻 LOT / EXP（避免误伤 created_at）
    (re.compile(r"\b(?:LOT|EXP)[:\s]*\d{4}[-/]\d{2}[-/]\d{2}\b"), "real-style_expiry_lot"),
]

# 占位符识别（须在场）
# 反拟真纪律：每段文本至少包含一个 <EXAMPLE_xxx> 占位（接受任意具体占位变体）
ANY_EXAMPLE_PLACEHOLDER_RE = re.compile(r"<EXAMPLE_[A-Z0-9_]+>")


# -----------------------------------------------------------------------
# 工具函数
# -----------------------------------------------------------------------


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                pytest.fail(f"{path} 第 {line_no} 行 JSON 解析失败: {e}")
            records.append(rec)
    return records


def _scan_forbidden(text: str, context: str) -> None:
    for pat, label in FORBIDDEN_PATTERNS:
        m = pat.search(text)
        if m:
            pytest.fail(f"{context} 命中禁用模式 {label}: {m.group(0)!r}")


def _check_required_placeholders(text: str, context: str) -> None:
    """反拟真纪律：每段文本/字段至少包含一个 <EXAMPLE_xxx> 占位。

    接受任意 <EXAMPLE_PATIENT> / <EXAMPLE_HOSPITAL> / <EXAMPLE_VISIT> /
    <EXAMPLE_DAY> / <EXAMPLE_COMPLAINT> / <EXAMPLE_PMH> 等具体占位变体；
    仅需出现 1 处即可（段落语境不同，关心维度不同）。
    """

    if not ANY_EXAMPLE_PLACEHOLDER_RE.search(text):
        pytest.fail(f"{context} 缺少任何 <EXAMPLE_xxx> 占位符")


# -----------------------------------------------------------------------
# registry.yaml
# -----------------------------------------------------------------------


class TestRegistrySeed:
    @pytest.fixture(scope="class")
    @classmethod
    def registry(cls) -> dict:
        return _load_yaml(Path(REGISTRY_PATH))

    def test_registry_exists_and_is_dict(self, registry: dict) -> None:
        assert isinstance(registry, dict), "registry.yaml 顶层必须是 mapping"

    def test_registry_agents_count(self, registry: dict) -> None:
        agents = registry.get("agents", [])
        assert 3 <= len(agents) <= 8, f"agents 数量应在 3–8 之间，实际 {len(agents)}"

    def test_registry_agent_ids_unique(self, registry: dict) -> None:
        ids = [a["agent_id"] for a in registry["agents"]]
        assert len(ids) == len(set(ids)), f"agent_id 不唯一: {ids}"

    def test_registry_prompt_hash_format(self, registry: dict) -> None:
        for a in registry["agents"]:
            h = a["prompt_hash"]
            assert isinstance(h, str), f"{a['agent_id']} prompt_hash 必须为字符串"
            assert len(h) == 64, f"{a['agent_id']} prompt_hash 应为 64 字符 SM3-hex，实际 {len(h)}"
            assert re.fullmatch(r"[0-9a-f]{64}", h), f"{a['agent_id']} prompt_hash 非小写 hex"

    def test_registry_required_fields(self, registry: dict) -> None:
        required = {"agent_id", "role", "department", "prompt_version",
                    "prompt_hash", "training_cutoff_month", "model_family", "notes"}
        for a in registry["agents"]:
            missing = required - set(a.keys())
            assert not missing, f"{a.get('agent_id')} 缺字段 {missing}"

    def test_registry_training_cutoff_format(self, registry: dict) -> None:
        for a in registry["agents"]:
            tcm = a["training_cutoff_month"]
            assert re.fullmatch(r"\d{4}-\d{2}", tcm), (
                f"{a['agent_id']} training_cutoff_month 应为 YYYY-MM 格式: {tcm!r}"
            )


# -----------------------------------------------------------------------
# prompts.jsonl — 200 段
# -----------------------------------------------------------------------


class TestPromptsJsonl:
    @pytest.fixture(scope="class")
    @classmethod
    def records(cls) -> list[dict]:
        return _load_jsonl(Path(PROMPTS_PATH))

    def test_count_is_200(self, records: list[dict]) -> None:
        assert len(records) == 200, f"应 200 段，实际 {len(records)}"

    def test_paragraph_id_format_and_unique(self, records: list[dict]) -> None:
        ids = [r["paragraph_id"] for r in records]
        assert all(re.fullmatch(r"para-\d{4}", pid) for pid in ids), (
            f"paragraph_id 应为 para-NNNN 格式，异常示例: {ids[:3]}"
        )
        assert len(ids) == len(set(ids)), f"paragraph_id 不唯一: 前 5 个 = {ids[:5]}"

    def test_required_fields(self, records: list[dict]) -> None:
        required = {"paragraph_id", "agent_id", "prompt_hash", "created_at", "hospital_id", "text"}
        for r in records:
            missing = required - set(r.keys())
            assert not missing, f"{r.get('paragraph_id')} 缺字段 {missing}"

    def test_text_length_within_bounds(self, records: list[dict]) -> None:
        for r in records:
            t = r["text"]
            assert isinstance(t, str) and t, f"{r['paragraph_id']} text 必须为非空字符串"
            assert len(t) <= 200, (
                f"{r['paragraph_id']} text 长度 {len(t)} 超过 200 上限"
            )

    def test_agent_id_in_registry(self, records: list[dict]) -> None:
        registry = _load_yaml(Path(REGISTRY_PATH))
        registered = {a["agent_id"] for a in registry["agents"]}
        for r in records:
            assert r["agent_id"] in registered, (
                f"{r['paragraph_id']} agent_id={r['agent_id']} 未在 registry.yaml 中"
            )

    def test_prompt_hash_matches_registry(self, records: list[dict]) -> None:
        registry = _load_yaml(Path(REGISTRY_PATH))
        agent_to_hash = {a["agent_id"]: a["prompt_hash"] for a in registry["agents"]}
        for r in records:
            assert r["prompt_hash"] == agent_to_hash[r["agent_id"]], (
                f"{r['paragraph_id']} prompt_hash 与 registry 不一致"
            )

    def test_forbidden_patterns_absent(self, records: list[dict]) -> None:
        for r in records:
            ctx = f"prompts.jsonl {r['paragraph_id']}"
            for fld in ("text", "paragraph_id", "agent_id", "hospital_id", "created_at"):
                _scan_forbidden(str(r.get(fld, "")), f"{ctx}.{fld}")


# -----------------------------------------------------------------------
# mock_emr/cases/case_0[1-5].yaml
# -----------------------------------------------------------------------


class TestMockCases:
    @pytest.fixture(scope="class", params=CASE_FILES)
    @classmethod
    def case(cls, request) -> dict:
        return _load_yaml(Path(mock_case_path(request.param)))

    def test_case_required_fields(self, case: dict, request) -> None:
        required = {"case_id", "hospital_id", "department", "visit_id", "paragraphs"}
        missing = required - set(case.keys())
        assert not missing, f"{request.param} 缺字段 {missing}"

    def test_case_paragraphs_shape(self, case: dict, request) -> None:
        paras = case["paragraphs"]
        assert 3 <= len(paras) <= 8, f"{request.param} paragraphs 数量应在 3–8 之间，实际 {len(paras)}"

        for p in paras:
            # 每段至少含 paragraph_id / source / text
            assert {"paragraph_id", "source", "text"} <= set(p.keys()), (
                f"{request.param} {p.get('paragraph_id')} 字段不足"
            )
            assert p["source"] in ("human", "ai"), (
                f"{request.param} {p['paragraph_id']} source 仅 human|ai，实际 {p['source']}"
            )

    def test_case_ai_paragraphs_have_agent_id(self, case: dict, request) -> None:
        registry = _load_yaml(Path(REGISTRY_PATH))
        registered = {a["agent_id"] for a in registry["agents"]}
        for p in case["paragraphs"]:
            if p["source"] == "ai":
                assert p.get("agent_id") in registered, (
                    f"{request.param} {p['paragraph_id']} ai 段落 agent_id 未注册: {p.get('agent_id')}"
                )
                assert p.get("prompt_hash"), (
                    f"{request.param} {p['paragraph_id']} ai 段落必须有 prompt_hash"
                )
            else:
                assert p.get("agent_id") in (None, ""), (
                    f"{request.param} {p['paragraph_id']} human 段落不应有 agent_id"
                )

    def test_case_forbidden_patterns_absent(self, case: dict) -> None:
        ctx = f"case_id={case.get('case_id')}"
        for fld in ("hospital_id", "visit_id", "admission_dummy", "discharge_dummy"):
            _scan_forbidden(str(case.get(fld, "")), f"{ctx}.{fld}")
        for p in case["paragraphs"]:
            pctx = f"{ctx} {p['paragraph_id']}"
            for fld in ("text", "author_role", "created_at"):
                _scan_forbidden(str(p.get(fld, "")), f"{pctx}.{fld}")


# -----------------------------------------------------------------------
# 占位符一致性（跨文件）
# -----------------------------------------------------------------------


class TestPlaceholderConsistency:
    def test_registry_uses_placeholders(self) -> None:
        registry = _load_yaml(Path(REGISTRY_PATH))
        # notes 字段允许使用 <EXAMPLE_xxx> 占位
        for a in registry["agents"]:
            notes = a.get("notes", "")
            _check_required_placeholders(notes, f"registry.yaml {a['agent_id']}.notes")

    def test_prompts_uses_placeholders(self) -> None:
        records = _load_jsonl(Path(PROMPTS_PATH))
        for r in records:
            _check_required_placeholders(
                r["text"], f"prompts.jsonl {r['paragraph_id']}.text"
            )

    def test_cases_use_placeholders(self) -> None:
        for fname in CASE_FILES:
            case = _load_yaml(Path(mock_case_path(fname)))
            for p in case["paragraphs"]:
                _check_required_placeholders(
                    p["text"], f"{fname} {p['paragraph_id']}.text"
                )


# -----------------------------------------------------------------------
# fixture 自检（供后续任务复用 sanity）
# -----------------------------------------------------------------------


class TestFixturesModule:
    def test_data_dir_and_mock_dir_resolved(self) -> None:
        assert os.path.isdir(DATA_DIR), f"DATA_DIR 不存在: {DATA_DIR}"
        assert os.path.isdir(MOCK_EMR_DIR), f"MOCK_EMR_DIR 不存在: {MOCK_EMR_DIR}"

    def test_minimal_paragraph_fixture(self) -> None:
        from tests.fixtures.minimal_paragraph import MINIMAL_AI_PARAGRAPH

        d = MINIMAL_AI_PARAGRAPH.to_dict()
        assert d["paragraph_id"] == "fixture-001"
        assert d["agent_id"] == "agent-rug-check-v1.7"
        assert len(d["prompt_hash"]) == 64