"""最小脱敏 paragraph fixture — 供后续任务（embed / extract / crypto）复用"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class MinimalParagraph:
    """最小 paragraph fixture，遵循 spec.md §4.1 字段契约的子集。

    字段：
      paragraph_id     — 段落 ID
      agent_id         — AI agent ID（None 表示真人段落）
      prompt_hash      — SM3 hex 占位（64 字符）
      created_at       — 段落创建时间（YYYY-MM-DD 占位）
      hospital_id      — 医院 ID 占位
      text             — 段落文本
    """

    paragraph_id: str
    agent_id: Optional[str]
    prompt_hash: Optional[str]
    created_at: str
    hospital_id: str
    text: str

    def to_dict(self) -> dict:
        return {
            "paragraph_id": self.paragraph_id,
            "agent_id": self.agent_id,
            "prompt_hash": self.prompt_hash,
            "created_at": self.created_at,
            "hospital_id": self.hospital_id,
            "text": self.text,
        }


# 1 段最小 AI 段落 fixture
MINIMAL_AI_PARAGRAPH = MinimalParagraph(
    paragraph_id="fixture-001",
    agent_id="agent-rug-check-v1.7",
    prompt_hash="9f3c2e1a4b5d6f7081928374a5b6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e",
    created_at="<EXAMPLE_DAY>-01",
    hospital_id="H-<EXAMPLE_HOSPITAL>",
    text="<EXAMPLE_AI_TEXT>",
)


def dump_jsonl(record: dict) -> str:
    """将单条记录序列化为 JSONL 行字符串（末尾带换行）。"""

    return json.dumps(record, ensure_ascii=False) + "\n"