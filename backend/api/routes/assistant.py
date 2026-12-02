"""AI Job Market Assistant API.

POST /api/assistant/chat   grounded answer with facts, citations, evidence and confidence
POST /api/assistant/query  hybrid retrieval only (no answer generation)
GET  /api/assistant/status which LLM provider is active (never exposes keys)
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from backend.rag import assistant
from backend.rag.llm import provider_info
from backend.vector_store import service

router = APIRouter(prefix="/api/assistant", tags=["assistant"])


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)
    entities: dict[str, Any] | None = None  # parsed entities of an earlier user turn, for follow-ups


class ChatRequest(BaseModel):
    message: str = Field(min_length=2, max_length=1000)
    history: list[Turn] = Field(default_factory=list, max_length=20)


class QueryRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    source: str | None = None
    role: str | None = Field(None, max_length=300)
    k: int = Field(10, ge=1, le=50)


@router.get("/status")
def status() -> dict[str, Any]:
    return provider_info()


@router.post("/chat")
async def chat(req: ChatRequest) -> dict[str, Any]:
    # CPU-bound (embeddings, reranker) and blocking I/O: keep it off the event loop.
    return await run_in_threadpool(assistant.chat, req.message, [t.model_dump() for t in req.history])


@router.post("/query")
async def query(req: QueryRequest) -> dict[str, Any]:
    try:
        return await run_in_threadpool(assistant.search_only, req.query, req.source, req.role, req.k)
    except service.IndexNotBuilt as exc:
        raise HTTPException(503, str(exc)) from None
