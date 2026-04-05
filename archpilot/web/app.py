from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from archpilot.config import get_settings
from archpilot.qa.chain import QAService, chunk_to_payload
from archpilot.storage.doc_registry import DocRegistry

settings = get_settings()
qa = QAService(settings)
registry = DocRegistry(settings)

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="ArchPilot", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None


class SessionRequest(BaseModel):
    session_id: str


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict:
    return {
        "status": "ok",
        "collection": settings.collection_name,
        "vector_store": settings.vector_db_url,
        "points": await run_in_threadpool(qa.retriever.store.count),
        "documents": len(registry.all()),
        "llm": settings.dashscope_llm_model,
        "embedding": settings.embedding_model,
        "device": settings.embedding_device,
    }


@app.get("/api/docs")
async def docs() -> dict:
    return {"documents": registry.all()}


@app.post("/api/session/clear")
async def clear_session(request: SessionRequest) -> dict:
    qa.sessions.clear(request.session_id)
    return {"status": "ok"}


@app.post("/api/chat")
async def chat(request: ChatRequest):
    prepared = await run_in_threadpool(qa.prepare, request.message, request.session_id)
    citations = [
        {**asdict(citation), "label": citation.label()} for citation in prepared.citations
    ]
    chunks = [chunk_to_payload(chunk) for chunk in prepared.retrieval.chunks]
    gated = prepared.retrieval.gated

    def event_stream():
        yield _sse(
            {
                "type": "sources",
                "citations": citations,
                "chunks": chunks,
                "gated": gated,
                "max_dense_score": round(prepared.retrieval.max_dense_score, 4),
            }
        )
        try:
            for delta in qa.stream(prepared, request.session_id):
                yield _sse({"type": "delta", "text": delta})
        except Exception as exc:  # 把流式错误也交给前端展示
            yield _sse({"type": "error", "message": f"生成回答失败：{exc}"})
            return
        yield _sse({"type": "done"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
