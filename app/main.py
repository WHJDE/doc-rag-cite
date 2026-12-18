"""FastAPI 入口：文档入库、问答、文档管理，以及一个零构建的单页前端。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings, load_settings
from .rag import answer_question
from .store import RagStore

STATIC_INDEX = Path(__file__).resolve().parent.parent / "static" / "index.html"


class DocIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1)
    source: str = Field(default="", max_length=500)


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    app = FastAPI(
        title="doc-rag-cite",
        description="带引用溯源的中文文档 RAG 问答服务（BM25 检索 + 可插拔 LLM）",
        version=__version__,
    )
    store = RagStore(settings.db_path, settings.max_chunk_chars, settings.chunk_overlap)
    app.state.settings = settings
    app.state.store = store

    @app.on_event("shutdown")
    def _shutdown() -> None:  # pragma: no cover - 进程退出时清理
        store.close()

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "llm": "configured" if settings.llm_base_url else "extractive-fallback",
            **store.stats(),
        }

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return STATIC_INDEX.read_text(encoding="utf-8")

    @app.post("/v1/docs", status_code=201)
    def add_doc(doc: DocIn) -> dict[str, Any]:
        try:
            return store.add_doc(doc.title, doc.content, doc.source)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/docs")
    def list_docs() -> dict[str, Any]:
        docs = store.list_docs()
        return {"items": docs, "total": len(docs)}

    @app.delete("/v1/docs/{doc_id}")
    def delete_doc(doc_id: int) -> dict[str, Any]:
        if not store.delete_doc(doc_id):
            raise HTTPException(status_code=404, detail="doc not found")
        return {"deleted": doc_id}

    @app.post("/v1/ask")
    def ask(payload: AskIn) -> dict[str, Any]:
        try:
            result = answer_question(store, settings, payload.question, payload.top_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        result["question"] = payload.question
        return result

    return app


app = create_app()
