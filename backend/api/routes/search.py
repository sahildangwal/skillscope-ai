"""Search and evidence API: semantic (FAISS) and keyword (BM25) passage search,
posting browser and per-document evidence (extracted skills with spans).

Hybrid fusion, reranking and answer generation are part of the RAG assistant
(Phase 6); this endpoint exposes the two retrieval channels separately.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import text

from backend.analytics import queries as q
from backend.api.routes.analytics import filters
from backend.database.connection import get_engine
from backend.vector_store import service

router = APIRouter(prefix="/api", tags=["search & evidence"])


def _passages(ids: list[int]) -> dict[int, dict[str, Any]]:
    if not ids:
        return {}
    with get_engine().connect() as conn:
        rows = conn.execute(text(
            """SELECT p.id, p.document_id, s.key AS source, p.text, p.metadata
               FROM rag_passages p JOIN data_sources s ON s.id = p.source_id
               WHERE p.id = ANY(:ids)"""), {"ids": ids})
        return {r.id: dict(r._mapping) for r in rows}


def _example_postings(document_ids: list[int], per_doc: int = 3) -> dict[int, list[dict[str, Any]]]:
    if not document_ids:
        return {}
    with get_engine().connect() as conn:
        rows = conn.execute(text(
            """SELECT document_id, source_record_id, job_title, company, country, posted_date FROM (
                   SELECT p.*, row_number() OVER (PARTITION BY p.document_id
                                                  ORDER BY p.posted_date DESC, p.id) AS rn
                   FROM job_postings p WHERE p.document_id = ANY(:ids)) x
               WHERE rn <= :k"""), {"ids": document_ids, "k": per_doc})
        out: dict[int, list[dict[str, Any]]] = {}
        for r in rows:
            out.setdefault(r.document_id, []).append(
                {k: v for k, v in r._mapping.items() if k != "document_id"})
        return out


@router.get("/search")
def search(
    query: str = Query(..., min_length=2, max_length=500),
    mode: Literal["semantic", "keyword"] = "semantic",
    source: str | None = None,
    role: str | None = Query(None, max_length=300),
    require_skills: bool = True,
    k: int = Query(10, ge=1, le=50),
) -> dict[str, Any]:
    flt = service.PassageFilter(source=source, role=role, require_skills=require_skills)
    try:
        hits = (service.semantic_search if mode == "semantic" else service.keyword_search)(query, k, flt)
    except service.IndexNotBuilt as exc:
        raise HTTPException(503, str(exc)) from None
    passages = _passages([h.passage_id for h in hits])
    examples = _example_postings(list({p["document_id"] for p in passages.values()}))
    results = []
    for rank, h in enumerate(hits, start=1):
        p = passages.get(h.passage_id)
        if p is None:
            continue
        results.append({"rank": rank, "score": round(h.score, 4), "passage_id": h.passage_id,
                        "document_id": p["document_id"], "source": p["source"], "text": p["text"],
                        "metadata": p["metadata"], "example_postings": examples.get(p["document_id"], [])})
    return {"query": query, "mode": mode,
            "score_meaning": "cosine similarity" if mode == "semantic" else "BM25 score",
            "results": results}


@router.get("/search/index-info")
def index_info() -> dict[str, Any]:
    try:
        return service.index_info()
    except service.IndexNotBuilt as exc:
        raise HTTPException(503, str(exc)) from None


@router.get("/evidence/postings")
def evidence_postings(f: q.Filters = Depends(filters), skill: str | None = None,
                      limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)) -> dict[str, Any]:
    return q.postings(f, skill=skill, limit=limit, offset=offset)


@router.get("/evidence/documents/{document_id}")
def evidence_document(document_id: int) -> dict[str, Any]:
    out = q.document_evidence(document_id)
    if out["document"] is None:
        raise HTTPException(404, "Document not found")
    return out
