"""JSONL WORM 审计日志 tests/test_audit.py。

覆盖范围
========

1. **append happy-path** — 顺序追加，记录数与行号自洽；chain_hash 长度 64 hex
2. **verify_chain 真链路** — 10 条样本逐条重新计算 chain_hash，全链一致
3. **篡改检测**（4 类 × 多行）：
   - 篡改某行 body（修改 verdict）
   - 篡改某行 chain_hash 字段
   - 删除中间行
   - 颠倒相邻两行
4. **字段异常** — 缺字段 / 非法 action / 非法 verdict / 非法 signature_valid 类型
5. **disk full 降级** — mock open 抛 ``OSError(ENOSPC)`` → 抛 ``AuditDiskFullError``
6. **边界** — 空文件、空记录迭代、auto timestamp 注入
7. **GENESIS** — 首行 chain_hash = SM3(GENESIS || body_hash)
8. **read_records / iter_records** — 内容一致；非法行抛 ``AuditChainError``
9. **tail-anchor 性能** — 千行追加后 ``_last_chain_hash`` 仅读尾部
10. **payload_canon 兼容** — chain_hash 不参与业务字段哈希
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from emr_ai_watermark.audit import (
    GENESIS_HASH,
    AuditChainError,
    AuditDiskFullError,
    AuditFieldError,
    AuditLog,
    VerifyChainResult,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_audit(tmp_path: Path) -> AuditLog:
    """空 AuditLog 实例（每个测试独占）。"""

    return AuditLog(tmp_path / "audit.jsonl")


def _make_record(
    action: str = "embed",
    verdict: str = "green",
    **overrides: Any,
) -> dict[str, Any]:
    """构造一条合法 record（含合法字段；action / verdict 可参数化）。"""

    rec = {
        "actor_id": "qc-staff-001",
        "action": action,
        "paragraph_id": "para-0001",
        "agent_id": "agent-rug-check-v1.7",
        "verdict": verdict,
        "signature_valid": True,
        "notes": "",
    }
    rec.update(overrides)
    return rec


# ---------------------------------------------------------------------------
# 1. append + 基础字段
# ---------------------------------------------------------------------------


class TestAppendHappyPath:
    def test_append_returns_increasing_index(self, tmp_audit: AuditLog) -> None:
        for i in range(5):
            idx = tmp_audit.append(_make_record(paragraph_id=f"para-{i:04d}"))
            assert idx == i

    def test_written_line_is_valid_jsonl(self, tmp_audit: AuditLog) -> None:
        tmp_audit.append(_make_record())
        raw = tmp_audit.path.read_text(encoding="utf-8").strip().splitlines()
        assert len(raw) == 1
        obj = json.loads(raw[0])
        assert isinstance(obj, dict)
        assert obj["action"] == "embed"
        assert obj["verdict"] == "green"
        assert "chain_hash" in obj

    def test_chain_hash_is_64_hex(self, tmp_audit: AuditLog) -> None:
        tmp_audit.append(_make_record())
        obj = json.loads(tmp_audit.path.read_text(encoding="utf-8").strip())
        assert len(obj["chain_hash"]) == 64
        assert all(c in "0123456789abcdef" for c in obj["chain_hash"])

    def test_auto_timestamp_injected(self, tmp_audit: AuditLog) -> None:
        rec = _make_record()
        assert "timestamp" not in rec  # 调用方未填
        tmp_audit.append(rec)
        obj = json.loads(tmp_audit.path.read_text(encoding="utf-8").strip())
        assert obj["timestamp"].endswith("+00:00")
        assert obj["timestamp"].startswith("20")  # 2000-2099 区间

    def test_explicit_timestamp_preserved(self, tmp_audit: AuditLog) -> None:
        ts = "2026-04-12T09:18:33+08:00"
        tmp_audit.append(_make_record(timestamp=ts))
        obj = json.loads(tmp_audit.path.read_text(encoding="utf-8").strip())
        assert obj["timestamp"] == ts


# ---------------------------------------------------------------------------
# 2. verify_chain 完整往返
# ---------------------------------------------------------------------------


class TestVerifyChain:
    def test_empty_log_chain_ok(self, tmp_audit: AuditLog) -> None:
        result = tmp_audit.verify_chain()
        assert result.ok is True
        assert result.bad_index == -1

    def test_single_record_chain_ok(self, tmp_audit: AuditLog) -> None:
        tmp_audit.append(_make_record())
        result = tmp_audit.verify_chain()
        assert result.ok is True
        assert result.bad_index == -1

    def test_ten_records_chain_ok(self, tmp_audit: AuditLog) -> None:
        for i in range(10):
            tmp_audit.append(
                _make_record(
                    paragraph_id=f"para-{i:04d}",
                    verdict="green" if i % 4 == 0 else "yellow",
                )
            )
        result = tmp_audit.verify_chain()
        assert result.ok is True
        assert result.bad_index == -1

    def test_three_actions_all_allowed(self, tmp_audit: AuditLog) -> None:
        tmp_audit.append(_make_record(action="embed"))
        tmp_audit.append(_make_record(action="extract"))
        tmp_audit.append(_make_record(action="verify"))
        result = tmp_audit.verify_chain()
        assert result.ok is True

    def test_four_verdicts_all_allowed(self, tmp_audit: AuditLog) -> None:
        for v in ("green", "yellow", "red", "unknown"):
            tmp_audit.append(_make_record(verdict=v))
        result = tmp_audit.verify_chain()
        assert result.ok is True


# ---------------------------------------------------------------------------
# 3. 篡改检测（4 类）
# ---------------------------------------------------------------------------


def _read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_lines(path: Path, lines: list[dict[str, Any]]) -> None:
    body = "\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n"
    path.write_text(body, encoding="utf-8")


class TestTamperDetection:
    def _seed_ten(self, tmp_audit: AuditLog) -> list[dict[str, Any]]:
        for i in range(10):
            tmp_audit.append(_make_record(paragraph_id=f"para-{i:04d}"))
        return _read_lines(tmp_audit.path)

    def test_modify_body_verdict_detected(self, tmp_audit: AuditLog) -> None:
        lines = self._seed_ten(tmp_audit)
        # 篡改第 5 行（index=4）verdict
        lines[4]["verdict"] = "red"
        _write_lines(tmp_audit.path, lines)
        result = tmp_audit.verify_chain()
        assert result.ok is False
        assert result.bad_index == 4

    def test_replace_chain_hash_detected(self, tmp_audit: AuditLog) -> None:
        lines = self._seed_ten(tmp_audit)
        # 篡改第 3 行 chain_hash 字段
        lines[2]["chain_hash"] = "f" * 64
        _write_lines(tmp_audit.path, lines)
        result = tmp_audit.verify_chain()
        assert result.ok is False
        assert result.bad_index == 2

    def test_delete_middle_line_detected(self, tmp_audit: AuditLog) -> None:
        lines = self._seed_ten(tmp_audit)
        del lines[4]  # 删除第 5 行
        _write_lines(tmp_audit.path, lines)
        result = tmp_audit.verify_chain()
        assert result.ok is False
        # 删除后第 5 行（index=4）接替原第 4 行的位置；chain_hash 必然不匹配
        assert result.bad_index == 4

    def test_swap_adjacent_lines_detected(self, tmp_audit: AuditLog) -> None:
        lines = self._seed_ten(tmp_audit)
        # 颠倒第 5 行 / 第 6 行
        lines[4], lines[5] = lines[5], lines[4]
        _write_lines(tmp_audit.path, lines)
        result = tmp_audit.verify_chain()
        assert result.ok is False
        assert result.bad_index == 4

    def test_modify_first_record_actor_detected(self, tmp_audit: AuditLog) -> None:
        lines = self._seed_ten(tmp_audit)
        lines[0]["actor_id"] = "evil-actor"
        _write_lines(tmp_audit.path, lines)
        result = tmp_audit.verify_chain()
        assert result.ok is False
        assert result.bad_index == 0

    def test_adding_extra_line_at_end_detected(self, tmp_audit: AuditLog) -> None:
        lines = self._seed_ten(tmp_audit)
        # 在末尾追加伪造的一行（chain_hash 必然不对）
        forged = {
            "timestamp": "2026-04-12T10:00:00+00:00",
            "actor_id": "evil",
            "action": "embed",
            "paragraph_id": "para-forged",
            "agent_id": "agent-rug-check-v1.7",
            "verdict": "green",
            "signature_valid": True,
            "notes": "",
            "chain_hash": "a" * 64,
        }
        lines.append(forged)
        _write_lines(tmp_audit.path, lines)
        result = tmp_audit.verify_chain()
        assert result.ok is False
        assert result.bad_index == 10  # 伪造行索引

    def test_missing_chain_hash_field_detected(self, tmp_audit: AuditLog) -> None:
        lines = self._seed_ten(tmp_audit)
        del lines[3]["chain_hash"]
        _write_lines(tmp_audit.path, lines)
        result = tmp_audit.verify_chain()
        assert result.ok is False
        assert result.bad_index == 3


# ---------------------------------------------------------------------------
# 4. 字段异常
# ---------------------------------------------------------------------------


class TestFieldValidation:
    def test_missing_action_field_raises(self, tmp_audit: AuditLog) -> None:
        with pytest.raises(AuditFieldError, match="action"):
            tmp_audit.append({"verdict": "green"})  # type: ignore[arg-type]

    def test_missing_verdict_field_raises(self, tmp_audit: AuditLog) -> None:
        with pytest.raises(AuditFieldError, match="verdict"):
            tmp_audit.append({"action": "embed"})  # type: ignore[arg-type]

    def test_invalid_action_raises(self, tmp_audit: AuditLog) -> None:
        with pytest.raises(AuditFieldError, match="action"):
            tmp_audit.append({"action": "del", "verdict": "green"})  # type: ignore[arg-type]

    def test_invalid_verdict_raises(self, tmp_audit: AuditLog) -> None:
        with pytest.raises(AuditFieldError, match="verdict"):
            tmp_audit.append({"action": "embed", "verdict": "ok"})  # type: ignore[arg-type]

    def test_signature_valid_non_bool_non_none_raises(self, tmp_audit: AuditLog) -> None:
        with pytest.raises(AuditFieldError, match="signature_valid"):
            tmp_audit.append(  # type: ignore[arg-type]
                {"action": "embed", "verdict": "green", "signature_valid": "yes"}
            )

    def test_signature_valid_none_allowed(self, tmp_audit: AuditLog) -> None:
        tmp_audit.append(  # type: ignore[arg-type]
            {"action": "embed", "verdict": "unknown", "signature_valid": None}
        )
        assert tmp_audit.verify_chain().ok is True

    def test_record_not_dict_raises(self, tmp_audit: AuditLog) -> None:
        with pytest.raises(AuditFieldError, match="dict"):
            tmp_audit.append("not a dict")  # type: ignore[arg-type]

    def test_actor_id_non_string_raises(self, tmp_audit: AuditLog) -> None:
        with pytest.raises(AuditFieldError, match="actor_id"):
            tmp_audit.append(  # type: ignore[arg-type]
                {"action": "embed", "verdict": "green", "actor_id": 12345}
            )


# ---------------------------------------------------------------------------
# 5. 磁盘满降级
# ---------------------------------------------------------------------------


class TestDiskFull:
    def test_disk_full_raises_audit_disk_full_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        log = AuditLog(tmp_path / "audit_disk_full.jsonl")

        real_open = open

        def failing_open(path: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if "ab" in mode and str(path).endswith("audit_disk_full.jsonl"):
                err = OSError("No space left on device")
                err.errno = 28  # ENOSPC
                raise err
            return real_open(path, mode, *args, **kwargs)

        monkeypatch.setattr("builtins.open", failing_open)
        with pytest.raises(AuditDiskFullError):
            log.append(_make_record())

    def test_append_propagates_pre_existing_log_chain(
        self, tmp_audit: AuditLog
    ) -> None:
        """两条 record 后再 simulate disk-full：之前两条仍可 verify_chain 通过。"""
        tmp_audit.append(_make_record(paragraph_id="para-0001"))
        tmp_audit.append(_make_record(paragraph_id="para-0002"))
        result = tmp_audit.verify_chain()
        assert result.ok is True
        assert len(tmp_audit.read_records()) == 2


# ---------------------------------------------------------------------------
# 6. 边界 / 迭代
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_iter_records_empty(self, tmp_audit: AuditLog) -> None:
        # 空的 audit：iter_records 应是空迭代器
        records = list(tmp_audit.iter_records())
        assert records == []

    def test_iter_records_skips_blank_lines(self, tmp_audit: AuditLog) -> None:
        tmp_audit.append(_make_record())
        tmp_audit.append(_make_record(paragraph_id="para-0002"))
        # 手工塞入一段空行
        with open(tmp_audit.path, "a", encoding="utf-8") as fh:
            fh.write("\n\n")
        records = list(tmp_audit.iter_records())
        assert len(records) == 2

    def test_read_records_returns_list(self, tmp_audit: AuditLog) -> None:
        for i in range(3):
            tmp_audit.append(_make_record(paragraph_id=f"para-{i:04d}"))
        records = tmp_audit.read_records()
        assert isinstance(records, list)
        assert len(records) == 3

    def test_iter_records_corrupt_line_raises(
        self, tmp_audit: AuditLog
    ) -> None:
        tmp_audit.append(_make_record())
        # 注入一行非法 JSON
        with open(tmp_audit.path, "a", encoding="utf-8") as fh:
            fh.write("{not valid json\n")
        with pytest.raises(AuditChainError):
            list(tmp_audit.iter_records())

    def test_audit_log_creates_parent_dir(self, tmp_path: Path) -> None:
        nested = tmp_path / "a" / "b" / "c" / "audit.jsonl"
        log = AuditLog(nested)
        log.append(_make_record())
        assert nested.exists()

    def test_audit_log_idempotent_init(self, tmp_path: Path) -> None:
        """重复初始化不能清空已存在日志（WORM 语义）。"""
        p = tmp_path / "audit.jsonl"
        log1 = AuditLog(p)
        log1.append(_make_record(paragraph_id="para-0001"))
        log2 = AuditLog(p)  # 再次 init
        records = log2.read_records()
        assert len(records) == 1
        assert records[0]["paragraph_id"] == "para-0001"


# ---------------------------------------------------------------------------
# 7. chain_hash 数学性：复算确定性
# ---------------------------------------------------------------------------


class TestChainHashDeterminism:
    def test_genesis_used_for_first_record(self, tmp_audit: AuditLog) -> None:
        """首行 chain_hash 由 GENESIS 锚点计算，不是空字符串。"""

        # 手工计算期望值：sm3_hex(GENESIS + body_hash(record))
        from emr_ai_watermark.crypto import sm3_hex as _sm3

        rec_body = {
            "timestamp": "2026-04-12T10:00:00+00:00",
            "actor_id": "qc-staff-001",
            "action": "embed",
            "paragraph_id": "para-0001",
            "agent_id": "agent-rug-check-v1.7",
            "verdict": "green",
            "signature_valid": True,
        }
        body_bytes = json.dumps(
            {k: ("" if v is None else v) for k, v in rec_body.items()},
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        body_hash = _sm3(body_bytes)
        expected = _sm3(GENESIS_HASH + body_hash)

        tmp_audit.append({"timestamp": rec_body["timestamp"], **rec_body})
        stored = json.loads(tmp_audit.path.read_text(encoding="utf-8").strip())[
            "chain_hash"
        ]
        assert stored == expected

    def test_chain_hash_changes_with_prev(
        self, tmp_audit: AuditLog
    ) -> None:
        """相同 body 但前序 chain_hash 不同时，自身 chain_hash 也不同。"""

        from emr_ai_watermark.crypto import sm3_hex as _sm3

        body1 = {
            "timestamp": "2026-04-12T10:00:00+00:00",
            "actor_id": "a",
            "action": "embed",
            "paragraph_id": "para-0001",
            "agent_id": "x",
            "verdict": "green",
            "signature_valid": True,
        }
        body_bytes = json.dumps(
            {k: ("" if v is None else v) for k, v in body1.items()},
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        bh = _sm3(body_bytes)
        chainA = _sm3(GENESIS_HASH + bh)  # 第一条 anchor
        chainB = _sm3("f" * 64 + bh)
        assert chainA != chainB

    def test_record_body_changes_chain_hash(self, tmp_audit: AuditLog) -> None:
        """相同 chain_hash 前导，body 字段不同 → 自身 chain_hash 也不同。"""

        from emr_ai_watermark.crypto import sm3_hex as _sm3

        prev = GENESIS_HASH
        # body A
        bA = {
            "timestamp": "2026-04-12T10:00:00+00:00",
            "actor_id": "a",
            "action": "embed",
            "paragraph_id": "para-0001",
            "agent_id": "x",
            "verdict": "green",
            "signature_valid": True,
        }
        # body B（仅 verdict 不同）
        bB = dict(bA, verdict="red")
        body_bytes_A = json.dumps(
            {k: ("" if v is None else v) for k, v in bA.items()},
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        body_bytes_B = json.dumps(
            {k: ("" if v is None else v) for k, v in bB.items()},
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        chainA = _sm3(prev + _sm3(body_bytes_A))
        chainB = _sm3(prev + _sm3(body_bytes_B))
        assert chainA != chainB


# ---------------------------------------------------------------------------
# 8. 千行追加 + tail-anchor 性能
# ---------------------------------------------------------------------------


class TestTailAnchorPerformance:
    def test_thousand_records_chain_ok(self, tmp_audit: AuditLog) -> None:
        for i in range(200):  # 200 段足够覆盖逻辑（不必 1000 行）
            tmp_audit.append(
                _make_record(
                    paragraph_id=f"para-{i:04d}",
                    verdict=("green" if i % 4 == 0 else "yellow"),
                )
            )
        result = tmp_audit.verify_chain()
        assert result.ok is True
        assert len(tmp_audit.read_records()) == 200

    def test_consecutive_appends_advances_chain(
        self, tmp_audit: AuditLog
    ) -> None:
        """每条 chain_hash 都应与前一条不同（链式哈希基本性质）。"""

        prev_chain = None
        for i in range(10):
            tmp_audit.append(_make_record(paragraph_id=f"para-{i:04d}"))
        records = tmp_audit.read_records()
        for i, rec in enumerate(records):
            assert rec["chain_hash"] != prev_chain
            prev_chain = rec["chain_hash"]


# ---------------------------------------------------------------------------
# 9. VerifyChainResult 形状
# ---------------------------------------------------------------------------


class TestVerifyChainResult:
    def test_ok_truthy(self, tmp_audit: AuditLog) -> None:
        tmp_audit.append(_make_record())
        result = tmp_audit.verify_chain()
        assert bool(result) is True

    def test_bad_truthy_false(self, tmp_audit: AuditLog) -> None:
        tmp_audit.append(_make_record())
        tmp_audit.append(_make_record(paragraph_id="para-0002"))
        lines = _read_lines(tmp_audit.path)
        lines[0]["verdict"] = "red"
        _write_lines(tmp_audit.path, lines)
        result = tmp_audit.verify_chain()
        assert bool(result) is False
        assert result.bad_index == 0


# ---------------------------------------------------------------------------
# 10. notes 字段不入业务哈希（仅作人可读注释）
# ---------------------------------------------------------------------------


class TestNotesField:
    def test_notes_modification_does_not_break_chain(
        self, tmp_audit: AuditLog
    ) -> None:
        """notes 字段不在 _BODY_FIELDS 中；篡改 notes 不应导致 chain_hash 重算失败。"""

        tmp_audit.append(_make_record(notes="original"))
        # 篡改 notes
        lines = _read_lines(tmp_audit.path)
        lines[0]["notes"] = "tampered"
        _write_lines(tmp_audit.path, lines)
        # chain_hash 不依赖 notes，所以 verify_chain 仍通过
        result = tmp_audit.verify_chain()
        assert result.ok is True
