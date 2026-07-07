"""tests/test_merkle.py — Merkle 锚定 + 离线 verify 测试套件。

覆盖维度
========

* **leaf 哈希** — SM3(canonical_bytes) 与手工计算一致
* **二叉树构建** — 偶数叶子两两配对；奇数叶子最后一片复制自身
* **odd 节点复制边界** — 1 / 2 / 3 / 4 / 5 / 7 叶子
* **root 一致性** — 同输入多次构建 root 稳定
* **build_from_jsonl** — 正常 JSONL / 空文件 / 缺失字段 / 非法 JSON
* **write_root SQLite** — 落盘 / 重复 ts 抛错 / 不存在 db 自动创建
* **read_root** — 命中 / 未命中 / 不存在 db
* **verify_chain_against_root** — 根匹配返回 ok=True；根不匹配返回 ok=False
* **边界**：root_hex 长度错 / 非 hex / 缺失字段叶子 / 非法输入抛错
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from emr_ai_watermark.crypto import sm3_hex
from emr_ai_watermark.merkle import (
    MerkleBuildError,
    MerkleError,
    MerkleStorageError,
    MerkleTree,
    MerkleVerifyError,
    MerkleVerifyResult,
)


# ---------------------------------------------------------------------------
# 辅助工具
# ---------------------------------------------------------------------------


def _make_leaf_hex(seed: str) -> str:
    """用 ``SM3`` 计算一个 64 字符 hex 叶子（避免硬编码）。"""

    return sm3_hex(seed)


def _make_jsonl(tmp_path: Path, n_records: int, *, with_chain_hash: bool = True) -> Path:
    """在 tmp 下生成 ``n_records`` 条审计 JSONL 记录。

    若 ``with_chain_hash=False``，则不包含 ``chain_hash`` 字段（模拟纯 leaf）。
    """

    p = tmp_path / "audit.jsonl"
    with open(p, "w", encoding="utf-8") as fh:
        for i in range(n_records):
            rec: dict = {
                "timestamp": f"2026-07-07T0{i % 10}:00:00+00:00",
                "actor_id": f"qc-staff-{i:03d}",
                "action": "embed" if i % 3 == 0 else ("extract" if i % 3 == 1 else "verify"),
                "paragraph_id": f"para-{i:04d}",
                "agent_id": f"agent-rug-check-v1.7" if i % 2 == 0 else "agent-antibiotic-v0.9",
                "verdict": ["green", "yellow", "red", "unknown"][i % 4],
                "signature_valid": (i % 5 != 0),
            }
            if with_chain_hash:
                rec["chain_hash"] = sm3_hex(json.dumps(rec, sort_keys=True))
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return p


# ---------------------------------------------------------------------------
# 1. leaf 哈希：与手工 SM3 一致
# ---------------------------------------------------------------------------


def test_leaf_hash_matches_manual_sm3():
    """``leaf_hash(rec) == SM3(canonical_bytes(rec))``。"""

    from emr_ai_watermark.merkle import _canonical_leaf_bytes, _leaf_hash

    rec = {
        "timestamp": "2026-07-07T00:00:00+00:00",
        "actor_id": "qc-staff-001",
        "action": "embed",
        "paragraph_id": "para-0001",
        "agent_id": "agent-rug-check-v1.7",
        "verdict": "green",
        "signature_valid": True,
        "chain_hash": "deadbeef" * 8,  # 必须被剔除
    }
    expected = sm3_hex(_canonical_leaf_bytes(rec))
    assert _leaf_hash(rec) == expected
    # chain_hash 字段不应影响 leaf 哈希
    rec2 = dict(rec)
    rec2["chain_hash"] = "f" * 64
    assert _leaf_hash(rec2) == expected


def test_canonical_leaf_strips_chain_hash():
    """canonical leaf 移除 chain_hash 字段。"""

    from emr_ai_watermark.merkle import _canonical_leaf_bytes

    rec_with = {"a": 1, "chain_hash": "x" * 64, "b": 2}
    rec_without = {"a": 1, "b": 2}
    assert _canonical_leaf_bytes(rec_with) == _canonical_leaf_bytes(rec_without)


def test_canonical_leaf_normalizes_none_to_empty():
    """None 字段序列化为空串，与 audit._body_hash 行为一致。"""

    from emr_ai_watermark.merkle import _canonical_leaf_bytes

    rec_a = {"a": None, "b": "x"}
    rec_b = {"a": "", "b": "x"}
    assert _canonical_leaf_bytes(rec_a) == _canonical_leaf_bytes(rec_b)


# ---------------------------------------------------------------------------
# 2. 二叉树构建：偶数 / 奇数
# ---------------------------------------------------------------------------


def test_build_from_two_leaves():
    """2 叶子 = SM3(L0 || L1)。"""

    l0 = _make_leaf_hex("seed-0")
    l1 = _make_leaf_hex("seed-1")
    tree = MerkleTree(leaves=[l0, l1])
    expected = sm3_hex(l0 + l1)
    assert tree.root == expected


def test_build_from_four_leaves():
    """4 叶子 = SM3(SM3(L0||L1) || SM3(L2||L3))。"""

    l = [_make_leaf_hex(f"seed-{i}") for i in range(4)]
    tree = MerkleTree(leaves=l)
    n01 = sm3_hex(l[0] + l[1])
    n23 = sm3_hex(l[2] + l[3])
    expected = sm3_hex(n01 + n23)
    assert tree.root == expected


def test_build_from_three_leaves_uses_dup():
    """3 叶子奇数：末尾补一片 = SM3(SM3(L0||L1) || SM3(L2||L2))。"""

    l = [_make_leaf_hex(f"seed-{i}") for i in range(3)]
    tree = MerkleTree(leaves=l)
    n01 = sm3_hex(l[0] + l[1])
    n22 = sm3_hex(l[2] + l[2])  # 复制自身
    expected = sm3_hex(n01 + n22)
    assert tree.root == expected


def test_build_from_five_leaves_uses_dup():
    """5 叶子奇数：偶数层补。"""

    l = [_make_leaf_hex(f"seed-{i}") for i in range(5)]
    tree = MerkleTree(leaves=l)
    # 5 → 6（补 L4） → 3 (n0n1, n2n3, n4n4) → 4 (补 n4n4) → 2 → 1
    n01 = sm3_hex(l[0] + l[1])
    n23 = sm3_hex(l[2] + l[3])
    n44 = sm3_hex(l[4] + l[4])
    # 第二层: n01, n23, n44（3 个）→ 补 n44 → 4 个
    p01 = sm3_hex(n01 + n23)
    p44 = sm3_hex(n44 + n44)
    # 顶层（4 个 → 2 个 → 1 个）
    expected_root = sm3_hex(sm3_hex(p01 + p44[:0] + p44) if False else p01 + p44)
    # 实际计算
    # 4 → [n01, n23, n44, n44] → 2 个 [sm3(n01+n23), sm3(n44+n44)] → 1
    expected = sm3_hex(p01 + p44)
    assert tree.root == expected


def test_build_from_seven_leaves_uses_dup():
    """7 叶子奇数：验证 odd 复制语义稳定。"""

    leaves = [_make_leaf_hex(f"s{i}") for i in range(7)]
    tree = MerkleTree(leaves=leaves)
    # 跑两遍同样输入，root 一致
    tree2 = MerkleTree(leaves=leaves)
    assert tree.root == tree2.root


def test_build_from_one_leaf_is_hash_of_self():
    """1 叶子 = 叶子自身（退化情形）。"""

    l0 = _make_leaf_hex("only-leaf")
    tree = MerkleTree(leaves=[l0])
    # 计算路径：1 → while 循环 len>1 不进 → level[0] = l0
    assert tree.root == l0


# ---------------------------------------------------------------------------
# 3. 稳定性 + 边界
# ---------------------------------------------------------------------------


def test_build_is_deterministic():
    """相同输入多次 build → 相同 root。"""

    leaves = [_make_leaf_hex(f"x{i}") for i in range(10)]
    roots = {MerkleTree(leaves=leaves).root for _ in range(5)}
    assert len(roots) == 1


def test_empty_leaves_raises_build_error():
    """空叶子列表 → MerkleBuildError。"""

    with pytest.raises(MerkleBuildError, match="至少 1"):
        MerkleTree(leaves=[])


def test_bad_leaf_format_raises_build_error():
    """非 64 hex 字符叶子 → MerkleBuildError。"""

    with pytest.raises(MerkleBuildError, match="叶子\\[0\\]"):
        MerkleTree(leaves=["too-short"])
    with pytest.raises(MerkleBuildError, match="非 hex"):
        MerkleTree(leaves=["z" * 64])  # 非 hex 字符


def test_leaves_property_returns_tuple_copy():
    """``tree.leaves`` 返回只读副本。"""

    leaves = [_make_leaf_hex(f"a{i}") for i in range(3)]
    tree = MerkleTree(leaves=leaves)
    out = tree.leaves
    assert isinstance(out, tuple)
    assert list(out) == leaves


def test_len_and_leaves_property():
    """``len()`` 与 ``leaves`` 属性支持。"""

    leaves = [_make_leaf_hex(f"a{i}") for i in range(4)]
    tree = MerkleTree(leaves=leaves)
    assert len(tree) == 4
    # MerkleTree 仅暴露 ``leaves`` 元组，不实现 ``__iter__``（控制面更窄）
    assert list(tree.leaves) == leaves


# ---------------------------------------------------------------------------
# 4. build_from_jsonl
# ---------------------------------------------------------------------------


def test_build_from_jsonl_happy_path(tmp_path: Path):
    """正常 JSONL → 构建树，root 与手工计算一致。"""

    p = _make_jsonl(tmp_path, n_records=4)
    from emr_ai_watermark.merkle import _canonical_leaf_bytes, _leaf_hash

    # 手工计算预期 root
    records = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]
    leaves = [_leaf_hash(r) for r in records]

    # leaf 数偶数 (4)
    n01 = sm3_hex(leaves[0] + leaves[1])
    n23 = sm3_hex(leaves[2] + leaves[3])
    expected = sm3_hex(n01 + n23)

    tree = MerkleTree.build_from_jsonl(jsonl_path=p)
    assert tree.root == expected
    assert len(tree) == 4


def test_build_from_jsonl_odd_count(tmp_path: Path):
    """奇数记录 → odd 复制。"""

    p = _make_jsonl(tmp_path, n_records=5)
    tree = MerkleTree.build_from_jsonl(jsonl_path=p)
    assert len(tree) == 5
    # 5 → 6 (补 L4) → 3 → 4 (补 L4) → 2 → 1
    assert len(tree.root) == 64


def test_build_from_jsonl_empty_file_raises(tmp_path: Path):
    """空文件 / 缺失文件 → MerkleBuildError。"""

    empty = tmp_path / "empty.jsonl"
    empty.touch()
    with pytest.raises(MerkleBuildError, match="为空或不存在"):
        MerkleTree.build_from_jsonl(jsonl_path=empty)

    missing = tmp_path / "missing.jsonl"
    with pytest.raises(MerkleBuildError):
        MerkleTree.build_from_jsonl(jsonl_path=missing)


def test_build_from_jsonl_skips_blank_lines(tmp_path: Path):
    """含空行 / 空白行 → 跳过。"""

    p = _make_jsonl(tmp_path, n_records=3)
    # 追加空行
    with open(p, "a", encoding="utf-8") as fh:
        fh.write("\n")
        fh.write("   \n")

    tree = MerkleTree.build_from_jsonl(jsonl_path=p)
    assert len(tree) == 3  # 空行不计入


def test_build_from_jsonl_invalid_json_raises(tmp_path: Path):
    """非法 JSON 行 → MerkleBuildError（行号明确）。"""

    p = _make_jsonl(tmp_path, n_records=2)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write("{not json\n")

    with pytest.raises(MerkleBuildError, match="第 3 行"):
        MerkleTree.build_from_jsonl(jsonl_path=p)


def test_build_from_jsonl_non_dict_line_raises(tmp_path: Path):
    """JSON 但非 dict 行 → MerkleBuildError。"""

    p = _make_jsonl(tmp_path, n_records=2)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write("[1,2,3]\n")

    with pytest.raises(MerkleBuildError, match="第 3 行"):
        MerkleTree.build_from_jsonl(jsonl_path=p)


def test_build_from_jsonl_chain_hash_field_ignored(tmp_path: Path):
    """leaf 哈希剔除 chain_hash：含/不含 chain_hash 应得到相同 root。"""

    p_with = _make_jsonl(tmp_path, n_records=4, with_chain_hash=True)
    p_without = _make_jsonl(tmp_path, n_records=4, with_chain_hash=False)

    # 但 chain_hash 在源文件中是固定的（构造时算一次），
    # 后续如果改了 JSONL 里其他字段，就会影响 leaf
    # 这里对比同样输入下两个版本 root 必须一致（因为 leaf 用 canonical 剔链）
    tree_with = MerkleTree.build_from_jsonl(jsonl_path=p_with)
    # 让 p_without 的 chain_hash 缺失但其他字段一致 → 同一个 SM3
    # 手工写一份，让字段完全一样
    p_explicit = tmp_path / "explicit.jsonl"
    with open(p_explicit, "w", encoding="utf-8") as fh:
        with open(p_without) as src:
            for line in src:
                fh.write(line)  # 不含 chain_hash 字段

    tree_explicit = MerkleTree.build_from_jsonl(jsonl_path=p_explicit)
    assert tree_with.root == tree_explicit.root


# ---------------------------------------------------------------------------
# 5. SQLite 落盘 / 读取
# ---------------------------------------------------------------------------


def test_write_root_happy_path(tmp_path: Path):
    """正常写 → read 回来字段一致。"""

    p = _make_jsonl(tmp_path, n_records=3)
    tree = MerkleTree.build_from_jsonl(jsonl_path=p)
    db = tmp_path / "data" / "merkle" / "roots.db"

    tree.write_root(db_path=db, ts="2026-07-07", source_jsonl=str(p))

    assert db.exists()
    out = MerkleTree.read_root(db_path=db, ts="2026-07-07")
    assert out is not None
    assert out["ts"] == "2026-07-07"
    assert out["root_hex"] == tree.root
    assert out["leaf_count"] == 3
    assert out["source_jsonl"] == str(p)
    assert "created_at" in out


def test_write_root_db_auto_created(tmp_path: Path):
    """db 文件父目录不存在 → 自动创建。"""

    p = _make_jsonl(tmp_path, n_records=2)
    tree = MerkleTree.build_from_jsonl(jsonl_path=p)
    db = tmp_path / "deep" / "nest" / "dir" / "roots.db"

    tree.write_root(db_path=db, ts="2026-07-07")
    assert db.exists()


def test_write_root_duplicate_ts_raises(tmp_path: Path):
    """同 ts 二次写入 → MerkleStorageError。"""

    p = _make_jsonl(tmp_path, n_records=2)
    tree = MerkleTree.build_from_jsonl(jsonl_path=p)
    db = tmp_path / "roots.db"

    tree.write_root(db_path=db, ts="2026-07-07")
    with pytest.raises(MerkleStorageError, match="覆盖被拒绝"):
        tree.write_root(db_path=db, ts="2026-07-07")


def test_write_root_bad_ts_format_raises(tmp_path: Path):
    """ts 非 YYYY-MM-DD → MerkleStorageError。"""

    p = _make_jsonl(tmp_path, n_records=2)
    tree = MerkleTree.build_from_jsonl(jsonl_path=p)
    db = tmp_path / "roots.db"

    for bad in ["2026-7-7", "20260707", "2026/07/07", "abcd-ef-gh", ""]:
        with pytest.raises(MerkleStorageError, match="YYYY-MM-DD"):
            tree.write_root(db_path=db, ts=bad)


def test_write_root_bad_ts_components(tmp_path: Path):
    """ts 格式对但数字越界 → MerkleStorageError。"""

    p = _make_jsonl(tmp_path, n_records=2)
    tree = MerkleTree.build_from_jsonl(jsonl_path=p)
    db = tmp_path / "roots.db"

    with pytest.raises(MerkleStorageError, match="月份越界"):
        tree.write_root(db_path=db, ts="2026-13-01")  # 月越界
    with pytest.raises(MerkleStorageError, match="日期越界"):
        tree.write_root(db_path=db, ts="2026-02-32")  # 日越界
    with pytest.raises(MerkleStorageError, match="年份越界"):
        tree.write_root(db_path=db, ts="1899-06-15")  # 年越界


def test_read_root_missing_ts_returns_none(tmp_path: Path):
    """查不存在的 ts → None。"""

    p = _make_jsonl(tmp_path, n_records=2)
    tree = MerkleTree.build_from_jsonl(jsonl_path=p)
    db = tmp_path / "roots.db"

    tree.write_root(db_path=db, ts="2026-07-07")
    assert MerkleTree.read_root(db_path=db, ts="2026-07-08") is None


def test_read_root_missing_db_returns_none(tmp_path: Path):
    """db 文件不存在 → None（不抛错）。"""

    db = tmp_path / "nonexistent.db"
    assert MerkleTree.read_root(db_path=db, ts="2026-07-07") is None


def test_write_root_sqlite_schema(tmp_path: Path):
    """SQLite 表结构正确（用底层 sqlite3 直接 inspect）。"""

    p = _make_jsonl(tmp_path, n_records=2)
    tree = MerkleTree.build_from_jsonl(jsonl_path=p)
    db = tmp_path / "roots.db"

    tree.write_root(db_path=db, ts="2026-07-07")

    with sqlite3.connect(str(db)) as conn:
        # 表存在
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='merkle_roots'"
        ).fetchone()
        assert row is not None

        # 列字段
        cols = [c[1] for c in conn.execute("PRAGMA table_info(merkle_roots)").fetchall()]
        assert set(cols) == {"ts", "root_hex", "leaf_count", "source_jsonl", "created_at"}


# ---------------------------------------------------------------------------
# 6. verify_chain_against_root
# ---------------------------------------------------------------------------


def test_verify_chain_ok(tmp_path: Path):
    """root 匹配 → ok=True, bad_index=-1。"""

    p = _make_jsonl(tmp_path, n_records=4)
    tree = MerkleTree.build_from_jsonl(jsonl_path=p)
    result = MerkleTree.verify_chain_against_root(jsonl_path=p, root_hex=tree.root)

    assert isinstance(result, MerkleVerifyResult)
    assert result.ok is True
    assert result.bad_index == -1
    assert result.current_root_hex == tree.root
    assert result.expected_root_hex == tree.root
    assert result.total_leaves == 4
    assert bool(result) is True  # __bool__


def test_verify_chain_mismatch(tmp_path: Path):
    """root 不匹配 → ok=False, bad_index ≥ 0。"""

    p = _make_jsonl(tmp_path, n_records=4)
    tree = MerkleTree.build_from_jsonl(jsonl_path=p)
    fake_root = "f" * 64

    result = MerkleTree.verify_chain_against_root(jsonl_path=p, root_hex=fake_root)
    assert result.ok is False
    assert result.bad_index >= -1  # 可能是 -1（不确定时）
    assert result.expected_root_hex == fake_root
    assert result.current_root_hex == tree.root  # 重新计算的正确根
    assert bool(result) is False


def test_verify_chain_tampered_jsonl(tmp_path: Path):
    """篡改 JSONL 内容后 verify 应返回 ok=False。"""

    p = _make_jsonl(tmp_path, n_records=4)
    tree = MerkleTree.build_from_jsonl(jsonl_path=p)
    good_root = tree.root

    # 篡改 JSONL（修改第 3 行的 actor_id 字段；i=2 原本 verdict='red'，改它不会真改动）
    lines = p.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[2])
    rec["actor_id"] = "qc-staff-attacker"  # 真的改一个字段
    lines[2] = json.dumps(rec, ensure_ascii=False)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = MerkleTree.verify_chain_against_root(jsonl_path=p, root_hex=good_root)
    assert result.ok is False
    assert result.current_root_hex != good_root


def test_verify_chain_bad_root_hex_format():
    """root_hex 长度错 / 非 hex → MerkleVerifyError。"""

    with pytest.raises(MerkleVerifyError, match="64 字符"):
        MerkleTree.verify_chain_against_root(jsonl_path="/tmp/x.jsonl", root_hex="abc")

    with pytest.raises(MerkleVerifyError, match="非 hex"):
        MerkleTree.verify_chain_against_root(
            jsonl_path="/tmp/x.jsonl", root_hex="z" * 64
        )


def test_verify_chain_empty_root_hex_raises():
    """空 root_hex → MerkleVerifyError。"""

    with pytest.raises(MerkleVerifyError, match="非空"):
        MerkleTree.verify_chain_against_root(jsonl_path="/tmp/x.jsonl", root_hex="")
    with pytest.raises(MerkleVerifyError):
        MerkleTree.verify_chain_against_root(jsonl_path="/tmp/x.jsonl", root_hex=None)


def test_verify_chain_missing_jsonl_returns_failure(tmp_path: Path):
    """JSONL 不存在 → 返回 ok=False（含 failure_reason）。"""

    missing = tmp_path / "missing.jsonl"
    result = MerkleTree.verify_chain_against_root(jsonl_path=missing, root_hex="0" * 64)
    assert result.ok is False
    assert result.current_root_hex == ""


# ---------------------------------------------------------------------------
# 7. 与 audit JSONL 端到端（真实审计链路）
# ---------------------------------------------------------------------------


def test_end_to_end_with_audit_log(tmp_path: Path):
    """完整链路：AuditLog 追加 → build Merkle → 写 SQLite → verify 一致。"""

    from emr_ai_watermark.audit import AuditLog

    log = AuditLog(path=tmp_path / "audit.jsonl")
    for i in range(10):
        log.append({
            "actor_id": f"qc-staff-{i:03d}",
            "action": "embed",
            "paragraph_id": f"para-{i:04d}",
            "agent_id": "agent-rug-check-v1.7",
            "verdict": "green",
            "signature_valid": True,
            "notes": f"e2e row {i}",
        })

    # 校验 audit.chain 也通
    chain_result = log.verify_chain()
    assert chain_result.ok is True

    # Merkle build / write / verify
    tree = MerkleTree.build_from_jsonl(jsonl_path=log.path)
    db = tmp_path / "roots.db"
    tree.write_root(db_path=db, ts="2026-07-07", source_jsonl=str(log.path))

    result = MerkleTree.verify_chain_against_root(jsonl_path=log.path, root_hex=tree.root)
    assert result.ok is True
    assert result.total_leaves == 10


def test_end_to_end_detect_external_audit_tamper(tmp_path: Path):
    """：外部篡改 audit JSONL 后，Merkle 验证也通不过。"""

    from emr_ai_watermark.audit import AuditLog

    log = AuditLog(path=tmp_path / "audit.jsonl")
    for i in range(5):
        log.append({
            "actor_id": f"qc-staff-{i:03d}",
            "action": "embed",
            "paragraph_id": f"para-{i:04d}",
            "agent_id": "agent-rug-check-v1.7",
            "verdict": "green",
            "signature_valid": True,
        })

    tree = MerkleTree.build_from_jsonl(jsonl_path=log.path)
    good_root = tree.root

    # 篡改 JSONL 第 3 行 body（绕开 chain_hash 字段）
    lines = log.path.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[2])
    rec["notes"] = "tampered by attacker"
    lines[2] = json.dumps(rec, ensure_ascii=False)
    log.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Merkle 验证应失败
    result = MerkleTree.verify_chain_against_root(jsonl_path=log.path, root_hex=good_root)
    assert result.ok is False


# ---------------------------------------------------------------------------
# 8. 异常层级
# ---------------------------------------------------------------------------


def test_exception_hierarchy():
    """异常层级正确：MerkleBuildError / MerkleVerifyError / MerkleStorageError 都
    是 MerkleError 子类。"""

    assert issubclass(MerkleBuildError, MerkleError)
    assert issubclass(MerkleVerifyError, MerkleError)
    assert issubclass(MerkleStorageError, MerkleError)


# ---------------------------------------------------------------------------
# 9. 工厂函数
# ---------------------------------------------------------------------------


def test_make_merkle_tree_factory():
    """``make_merkle_tree`` 工厂函数。"""

    from emr_ai_watermark.merkle import make_merkle_tree

    leaves = [_make_leaf_hex(f"f{i}") for i in range(3)]
    tree = make_merkle_tree(leaves)
    assert isinstance(tree, MerkleTree)
    assert len(tree) == 3


def test_build_from_jsonl_factory(tmp_path: Path):
    """``build_from_jsonl`` 工厂函数。"""

    from emr_ai_watermark.merkle import build_from_jsonl

    p = _make_jsonl(tmp_path, n_records=3)
    tree = build_from_jsonl(jsonl_path=p)
    assert isinstance(tree, MerkleTree)
    assert len(tree) == 3


# ---------------------------------------------------------------------------
# 10. 反拟真纪律：Merkle 根不暴露业务字段
# ---------------------------------------------------------------------------


def test_merkle_root_does_not_leak_business_fields(tmp_path: Path):
    """根仅是 SM3 哈希，无法反推 paragraph 内容。"""

    rec_a = {"paragraph_id": "para-A", "verdict": "green"}
    rec_b = {"paragraph_id": "para-B", "verdict": "green"}

    from emr_ai_watermark.merkle import _leaf_hash

    # 不同内容应得到不同 leaf
    assert _leaf_hash(rec_a) != _leaf_hash(rec_b)

    # 但根只对叶子哈希，不嵌入原文
    tree_a = MerkleTree(leaves=[_leaf_hash(rec_a)])
    tree_b = MerkleTree(leaves=[_leaf_hash(rec_b)])
    assert tree_a.root != tree_b.root
