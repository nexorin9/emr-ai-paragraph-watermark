"""Mock EMR FastAPI 服务（PoC）。

对外端点
--------
GET  /healthz              liveness ping（进程在线即可返回 200）
GET  /ready                依赖（registry 路径可读、内部存储就绪）是否齐备
POST /DocumentReference    提交一条嵌入段落；body 必须含 paragraph_id；
                           持久化到内存 store 并按 paragraph_id 索引
GET  /DocumentReference/{id}  按 ID 取出嵌入段落原始 payload

设计原则
--------
1. 完全离线 / 进程内：不写任何持久化磁盘；重启即丢。
2. 不接入真实 HIS；仅作为 EMR 适配层的端到端可达性证明。
3. 不依赖 fhir_adapter（task 27 / 28）字段；当前 body 即 embed.embedded_to_dict
   的输出去掉 ``original_text`` 字段；扩展字段命名空间为
   ``https://example.org/fhir/ai-watermark``，等 task 27 接入后做对齐。
"""

from __future__ import annotations

import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from emr_ai_watermark.config import load_config

__all__ = ["app", "create_app", "DocumentReferenceStore", "StoreError"]


# --- Errors -----------------------------------------------------------------


class StoreError(Exception):
    """Mock EMR 内部存储异常（duplicate paragraph_id / 容量不足等）。"""


# --- 在进程内 dict 存储 ------------------------------------------------------


class DocumentReferenceStore:
    """线程安全的内存 DocumentReference 存储。

    设计目的：PoC 唯一关键能力是验证 fastapi 接入层与嵌入段落 JSON
    round-trip；不引入 sqlite / 文件持久化，避免对运行环境的隐式假设。"""

    def __init__(self, max_size: int = 1024) -> None:
        self._items: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._max_size = max_size

    def put(self, item: Dict[str, Any]) -> str:
        """新增一条；``paragraph_id`` 缺失或重复时抛 StoreError。"""
        paragraph_id = item.get("paragraph_id")
        if not paragraph_id or not isinstance(paragraph_id, str):
            raise StoreError("paragraph_id 缺失或非字符串")
        with self._lock:
            if paragraph_id in self._items:
                raise StoreError(f"paragraph_id={paragraph_id} 已存在")
            if len(self._items) >= self._max_size:
                raise StoreError(f"store 已满（max_size={self._max_size}）")
            self._items[paragraph_id] = dict(item)
        return paragraph_id

    def get(self, paragraph_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            item = self._items.get(paragraph_id)
        return None if item is None else dict(item)

    def list_ids(self) -> list[str]:
        with self._lock:
            return list(self._items.keys())

    def size(self) -> int:
        with self._lock:
            return len(self._items)


# --- Pydantic 请求/响应模型 --------------------------------------------------


AI_WATERMARK_NS = "https://example.org/fhir/ai-watermark"


class DocumentReferenceBody(BaseModel):
    """POST /DocumentReference 的请求体。

    与 ``emr_ai_watermark.embed.embedded_to_dict`` 对齐；
    ``signed_text`` 是含零宽 / 同义改写水印的文本主载体，
    其他字段描述水印通道与签名元数据。"""

    paragraph_id: str = Field(min_length=1, max_length=128)
    agent_id: str = Field(min_length=1, max_length=128)
    prompt_hash: str = Field(min_length=8, max_length=128)
    created_at: str = Field(min_length=1, max_length=64)
    hospital_id: str = Field(min_length=1, max_length=64)
    signed_text: str
    signature: str = Field(default="", max_length=4096)
    zwc_payload: str = Field(default="", max_length=8192)
    paraphrase_diff: Any = Field(default_factory=dict)
    fallback_path: str = Field(default="both", max_length=32)
    notes: str = Field(default="", max_length=2048)

    model_config = {"extra": "allow"}


class DocumentReferenceResponse(DocumentReferenceBody):
    """POST /DocumentReference 响应；在 body 基础上补充 server-side 字段。"""

    resourceType: str = Field(default="DocumentReference", frozen=True)
    id: str
    meta: Dict[str, Any] = Field(default_factory=dict)
    extension: list[Dict[str, Any]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    time: str


class ReadinessResponse(BaseModel):
    status: str
    store_size: int
    registry_path_readable: bool


# --- App 工厂 ----------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_extension(body: DocumentReferenceBody) -> list[Dict[str, Any]]:
    """把水印相关字段塞进 FHIR R4 extension（PoC）。

    字段命名遵循 spec.md §4.4 / task 27 / 28：
    ai-watermark-zwc-payload / ai-watermark-paraphrase-diff /
    ai-watermark-signature / ai-watermark-agent-id /
    ai-watermark-prompt-hash；namespace = AI_WATERMARK_NS。
    """
    extensions: list[Dict[str, Any]] = []

    def make_ext(url: str, value: Any) -> Dict[str, Any]:
        ext: Dict[str, Any] = {
            "url": f"{AI_WATERMARK_NS}/{url}",
        }
        if isinstance(value, str):
            ext["valueString"] = value
        elif isinstance(value, (int, float)):
            ext["valueDecimal"] = float(value)
        elif isinstance(value, bool):
            ext["valueBoolean"] = value
        else:
            ext["valueString"] = str(value)
        return ext

    extensions.append(make_ext("ai-watermark-agent-id", body.agent_id))
    extensions.append(make_ext("ai-watermark-prompt-hash", body.prompt_hash))
    if body.zwc_payload:
        extensions.append(make_ext("ai-watermark-zwc-payload", body.zwc_payload))
    if body.signature:
        extensions.append(make_ext("ai-watermark-signature", body.signature))
    if body.paraphrase_diff:
        # 复杂类型统一序列化进 valueString（PoC 简化）
        import json

        extensions.append(
            make_ext("ai-watermark-paraphrase-diff", json.dumps(body.paraphrase_diff, ensure_ascii=False))
        )
    extensions.append(make_ext("ai-watermark-fallback-path", body.fallback_path))
    return extensions


def create_app(store: Optional[DocumentReferenceStore] = None) -> FastAPI:
    """构造 FastAPI app；允许注入 store 便于测试。"""
    app = FastAPI(
        title="Mock EMR (AI Watermark PoC)",
        version="0.1.0",
        description="进程内存储的 HIS/EMR 替身，仅用于段落级水印端到端 demo。",
    )
    state_store: DocumentReferenceStore = store or DocumentReferenceStore()

    @app.get("/healthz", response_model=HealthResponse, tags=["health"])
    def healthz() -> HealthResponse:
        """Liveness probe —— 仅校验进程是否可响应。"""
        return HealthResponse(status="ok", time=_now_iso())

    @app.get("/ready", response_model=ReadinessResponse, tags=["health"])
    def ready() -> ReadinessResponse:
        """Readiness probe —— 校验 registry 路径可读 + store 就绪。"""
        try:
            cfg = load_config()
            readable = os.path.isfile(str(cfg.registry_path))
        except Exception:
            readable = False
        return ReadinessResponse(
            status="ok" if readable else "degraded",
            store_size=state_store.size(),
            registry_path_readable=readable,
        )

    @app.post(
        "/DocumentReference",
        response_model=DocumentReferenceResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["document"],
    )
    def create_document_reference(body: DocumentReferenceBody) -> DocumentReferenceResponse:
        """落库一条嵌入段落；落库失败抛 409。"""
        try:
            state_store.put(body.model_dump())
        except StoreError as e:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))

        resource_id = body.paragraph_id or uuid.uuid4().hex
        meta = {
            "versionId": "1",
            "lastUpdated": _now_iso(),
            "source": "mock-emr-ai-watermark",
        }
        return DocumentReferenceResponse(
            **body.model_dump(),
            id=resource_id,
            meta=meta,
            extension=_build_extension(body),
        )

    @app.get(
        "/DocumentReference/{document_id}",
        response_model=DocumentReferenceResponse,
        tags=["document"],
    )
    def get_document_reference(document_id: str) -> DocumentReferenceResponse:
        """按 ID 取出嵌入段落；缺失抛 404。"""
        item = state_store.get(document_id)
        if item is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not found")

        # 重新构造 extension（确保命名空间一致）
        body = DocumentReferenceBody.model_validate(item)
        return DocumentReferenceResponse(
            **body.model_dump(),
            id=document_id,
            meta={
                "versionId": "1",
                "lastUpdated": _now_iso(),
                "source": "mock-emr-ai-watermark",
            },
            extension=_build_extension(body),
        )

    # 测试时可读 store
    app.state.store = state_store  # type: ignore[attr-defined]
    return app


# 默认 app（uvicorn mock_emr.server:app 直接运行）
app = create_app()


def main() -> None:  # pragma: no cover - 手动运行入口
    """``python -m mock_emr.server`` 启动入口。"""
    import uvicorn

    uvicorn.run(
        "mock_emr.server:app",
        host="127.0.0.1",
        port=int(os.environ.get("MOCK_EMR_PORT", "8088")),
        reload=False,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
