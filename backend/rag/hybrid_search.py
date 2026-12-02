"""Hybrid retrieval: semantic (FAISS) + keyword (BM25), fused with Reciprocal
Rank Fusion over several query variants, then optionally reranked.

RRF score of a passage = sum over (query, method) lists of 1 / (k + rank).
It needs no score normalisation between cosine similarity and BM25, and a
passage found by both methods (or for several query variants) rises.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import text

from backend.database.connection import get_engine
from backend.vector_store import service

logger = logging.getLogger(__name__)
RRF_K = 60


@dataclass
class Candidate:
    passage_id: int
    rrf: float = 0.0
    semantic: float | None = None  # best cosine similarity across query variants
    keyword: float | None = None  # best BM25 score across query variants
    found_by: set[str] = field(default_factory=set)
    rerank: float | None = None
    row: dict[str, Any] | None = None


def rrf_fuse(ranked_lists: list[tuple[str, list[tuple[int, float]]]], k: int = RRF_K) -> dict[int, Candidate]:
    """``ranked_lists``: (method, [(passage_id, score), ...] best first)."""
    out: dict[int, Candidate] = {}
    for method, hits in ranked_lists:
        for rank, (pid, score) in enumerate(hits, start=1):
            c = out.setdefault(pid, Candidate(pid))
            c.rrf += 1.0 / (k + rank)
            c.found_by.add(method)
            if method == "semantic":
                c.semantic = max(score, c.semantic or float("-inf"))
            else:
                c.keyword = max(score, c.keyword or float("-inf"))
    return out


def _load_rows(ids: list[int]) -> dict[int, dict[str, Any]]:
    if not ids:
        return {}
    with get_engine().connect() as conn:
        rows = conn.execute(text(
            """SELECT p.id, p.document_id, s.key AS source, p.text, p.metadata FROM rag_passages p
               JOIN data_sources s ON s.id = p.source_id WHERE p.id = ANY(:ids)"""), {"ids": ids})
        return {r.id: dict(r._mapping) for r in rows}


def retrieve(queries: list[str], flt: service.PassageFilter, k: int = 8, per_list: int = 30,
             rerank_query: str | None = None, use_reranker: bool = True) -> list[Candidate]:
    lists: list[tuple[str, list[tuple[int, float]]]] = []
    for qtext in queries:
        lists.append(("semantic", [(h.passage_id, h.score) for h in service.semantic_search(qtext, per_list, flt)]))
        lists.append(("keyword", [(h.passage_id, h.score) for h in service.keyword_search(qtext, per_list, flt)]))
    fused = sorted(rrf_fuse(lists).values(), key=lambda c: -c.rrf)[: max(k * 3, 20)]
    rows = _load_rows([c.passage_id for c in fused])
    for c in fused:
        c.row = rows.get(c.passage_id)
    fused = [c for c in fused if c.row]
    if use_reranker and fused:
        try:
            from backend.rag.reranker import rerank

            scores = rerank(rerank_query or queries[0], [c.row["text"] for c in fused])
            for c, s in zip(fused, scores):
                c.rerank = float(s)
            fused.sort(key=lambda c: -c.rerank)
        except Exception:  # the reranker is optional; keep the RRF order
            logger.exception("Reranker failed; using fusion order")
    return fused[:k]
