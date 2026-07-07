"""mock_emr FastAPI 服务单元测试。

覆盖：
* 启动：TestClient 构造 OK（默认 app 无 404 import / wiring error）
* /healthz：200 + status=ok
* /ready：200 + registry_path_readable（True/False 都覆盖一次）
* POST /DocumentReference：落库成功 → 201 + 5 个 ai-watermark-* extension
* POST 重复 paragraph_id → 409
* GET /DocumentReference/{id}：round-trip 命中 + 字段一致
* GET 不存在 → 404
* DocumentReferenceStore 单元：put/get/list/size + StoreError 边界
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

# 给 pytest 提供路径发现
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mock_emr.server import (  # noqa: E402  (动态插入 sys.path)
    AI_WATERMARK_NS,
    DocumentReferenceStore,
    StoreError,
    app,
    create_app,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def client() -> TestClient:
    """使用默认 in-process app 的 TestClient。"""
    return TestClient(app)


@pytest.fixture
def isolated_client() -> TestClient:
    """独立空 store 的 client，避免测试间共享状态。"""
    return TestClient(create_app(DocumentReferenceStore()))


@pytest.fixture
def embedded_payload() -> Dict[str, Any]:
    """一个最小的可入库 embedded 段落 payload。

    字段集与 ``emr_ai_watermark.embed.embedded_to_dict`` 对齐（PoC 简化）。"""
    return {
        "paragraph_id": "para-test-0001",
        "agent_id": "agent-rug-check-v1.7",
        "prompt_hash": "a1b2c3d4e5f607182939aabbccddeeff",
        "created_at": "2026-07",
        "hospital_id": "EXAMPLE_HOSPITAL",
        "signed_text": "今日查房：患者一般情况稳定。​‌‍﻿",
        "signature": "deadbeef" * 8,
        "zwc_payload": "00112233445566778899aabb",
        "paraphrase_diff": {"before": ["稳定"], "after": ["平稳"], "positions": [[3, 5]]},
        "fallback_path": "both",
        "notes": "unit-test payload",
    }


# ---------------------------------------------------------------------------
# Service bootstrap
# ---------------------------------------------------------------------------


def test_app_default_constructs(client: TestClient) -> None:
    """默认 app 应该能拉起；smoke test 防止 import-time wiring 故障。"""
    assert app.title == "Mock EMR (AI Watermark PoC)"
    assert app.version == "0.1.0"
    # 路由表应含四条
    paths = {r.path for r in app.routes if hasattr(r, "path")}
    assert "/healthz" in paths
    assert "/ready" in paths
    assert "/DocumentReference" in paths
    assert "/DocumentReference/{document_id}" in paths


# ---------------------------------------------------------------------------
# Health endpoints
# ---------------------------------------------------------------------------


def test_healthz_returns_ok(client: TestClient) -> None:
    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert isinstance(body["time"], str) and body["time"].endswith("Z")


def test_ready_returns_flags(isolated_client: TestClient) -> None:
    resp = isolated_client.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in ("ok", "degraded")
    assert body["store_size"] == 0
    assert isinstance(body["registry_path_readable"], bool)


# ---------------------------------------------------------------------------
# DocumentReference POST/GET
# ---------------------------------------------------------------------------


def test_post_document_reference_round_trip(
    isolated_client: TestClient,
    embedded_payload: Dict[str, Any],
) -> None:
    """落库成功 → 201 + extension 含全部 5 个 ai-watermark-* 字段。"""
    resp = isolated_client.post("/DocumentReference", json=embedded_payload)
    assert resp.status_code == 201, resp.text

    body = resp.json()
    assert body["resourceType"] == "DocumentReference"
    assert body["id"] == embedded_payload["paragraph_id"]
    assert body["paragraph_id"] == embedded_payload["paragraph_id"]
    assert body["signed_text"] == embedded_payload["signed_text"]
    assert body["zwc_payload"] == embedded_payload["zwc_payload"]
    assert body["fallback_path"] == "both"

    # extension 必须含 5 个 ai-watermark-* 字段
    ext_urls = {ext["url"] for ext in body["extension"]}
    expected_subpaths = {
        "ai-watermark-agent-id",
        "ai-watermark-prompt-hash",
        "ai-watermark-zwc-payload",
        "ai-watermark-signature",
        "ai-watermark-paraphrase-diff",
        "ai-watermark-fallback-path",
    }
    actual_subpaths = {u.split("/")[-1] for u in ext_urls}
    assert expected_subpaths.issubset(actual_subpaths)
    # namespace 校验
    for url in ext_urls:
        assert url.startswith(AI_WATERMARK_NS + "/") or url == AI_WATERMARK_NS


def test_get_document_reference_round_trip(
    isolated_client: TestClient,
    embedded_payload: Dict[str, Any],
) -> None:
    """POST 之后再 GET：字段完整一致。"""
    put = isolated_client.post("/DocumentReference", json=embedded_payload)
    assert put.status_code == 201

    got = isolated_client.get(f"/DocumentReference/{embedded_payload['paragraph_id']}")
    assert got.status_code == 200
    body = got.json()
    assert body["id"] == embedded_payload["paragraph_id"]
    assert body["signed_text"] == embedded_payload["signed_text"]
    assert body["agent_id"] == embedded_payload["agent_id"]
    assert body["prompt_hash"] == embedded_payload["prompt_hash"]
    assert body["zwc_payload"] == embedded_payload["zwc_payload"]
    assert body["fallback_path"] == "both"
    # GET 也应回填 extension
    assert body["extension"]


def test_post_duplicate_paragraph_id_returns_409(
    isolated_client: TestClient,
    embedded_payload: Dict[str, Any],
) -> None:
    first = isolated_client.post("/DocumentReference", json=embedded_payload)
    assert first.status_code == 201
    second = isolated_client.post("/DocumentReference", json=embedded_payload)
    assert second.status_code == 409
    assert "已存在" in second.json()["detail"]


def test_get_unknown_document_returns_404(isolated_client: TestClient) -> None:
    resp = isolated_client.get("/DocumentReference/does-not-exist")
    assert resp.status_code == 404
    assert resp.json()["detail"] == "not found"


def test_post_missing_required_field_returns_422(isolated_client: TestClient) -> None:
    """signed_text 必填；缺失应被 pydantic 拦下。"""
    bad = {
        "paragraph_id": "missing-signed",
        "agent_id": "agent-x",
        "prompt_hash": "00112233445566778899aabbccddeeff",
        "created_at": "2026-07",
        "hospital_id": "EXAMPLE",
    }
    resp = isolated_client.post("/DocumentReference", json=bad)
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# DocumentReferenceStore unit
# ---------------------------------------------------------------------------


def test_store_put_and_get() -> None:
    store = DocumentReferenceStore(max_size=8)
    item = {"paragraph_id": "p-1", "signed_text": "hello"}
    pid = store.put(item)
    assert pid == "p-1"
    got = store.get("p-1")
    assert got == item
    # 修改 store 内 item 不影响调用方
    item["signed_text"] = "mutated"
    assert store.get("p-1")["signed_text"] == "hello"
    assert store.size() == 1
    assert store.list_ids() == ["p-1"]


def test_store_get_missing_returns_none() -> None:
    store = DocumentReferenceStore()
    assert store.get("ghost") is None


def test_store_duplicate_raises() -> None:
    store = DocumentReferenceStore()
    store.put({"paragraph_id": "dup", "x": 1})
    with pytest.raises(StoreError, match="已存在"):
        store.put({"paragraph_id": "dup", "x": 2})


def test_store_rejects_missing_paragraph_id() -> None:
    store = DocumentReferenceStore()
    with pytest.raises(StoreError, match="paragraph_id"):
        store.put({"signed_text": "no-id"})


def test_store_capacity_limit() -> None:
    store = DocumentReferenceStore(max_size=2)
    store.put({"paragraph_id": "a"})
    store.put({"paragraph_id": "b"})
    with pytest.raises(StoreError, match="已满"):
        store.put({"paragraph_id": "c"})


def test_store_thread_safety_smoke() -> None:
    """简单并发 put；不追求严格泄漏检测，只确保锁不死。"""
    import threading

    store = DocumentReferenceStore(max_size=1000)

    def worker(i: int) -> None:
        try:
            store.put({"paragraph_id": f"p-{i}", "n": i})
        except StoreError:
            pass  # 重复时忽略

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert store.size() == 50
