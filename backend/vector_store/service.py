"""Process-wide access to the retrieval indexes and query encoder.

Indexes are loaded lazily and reloaded if their manifest changes (e.g. after
``python -m backend.embeddings.indexing index``).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
from sqlalchemy import text

from backend.api.cache import ttl_cache
from backend.config import get_settings
from backend.database.connection import get_engine
from backend.vector_store.bm25_store import BM25Store
from backend.vector_store.faiss_store import FaissStore

_lock = threading.Lock()
_state: dict = {}


class IndexNotBuilt(RuntimeError):
    pass


def _stores() -> tuple[FaissStore, BM25Store]:
    from backend.embeddings.indexing import bm25_dir, index_dir

    manifest = index_dir() / "manifest.json"
    if not manifest.exists() or not (bm25_dir() / "bm25_meta.json").exists():
        raise IndexNotBuilt("Retrieval indexes are not built. Run: python -m backend.embeddings.indexing all")
    stamp = (manifest.stat().st_mtime, (bm25_dir() / "bm25_meta.json").stat().st_mtime)
    with _lock:
        if _state.get("stamp") != stamp:
            _state["faiss"] = FaissStore.load(index_dir())
            _state["bm25"] = BM25Store.load(bm25_dir())
            _state["stamp"] = stamp
        return _state["faiss"], _state["bm25"]


def encode_query(query: str) -> np.ndarray:
    from backend.nlp.semantic_matcher import load_model

    model = load_model(get_settings().embedding_model)
    return np.asarray(model.encode([query], normalize_embeddings=True), dtype=np.float32)


@dataclass(frozen=True)
class PassageFilter:
    source: str | None = None
    role: str | None = None
    require_skills: bool = True  # skip passages for postings that list no skills

    def allowed_ids(self) -> np.ndarray | None:
        return _allowed_ids(self)


@ttl_cache(seconds=600, maxsize=64)
def _allowed_ids(flt: PassageFilter) -> np.ndarray | None:
    if not (flt.source or flt.role or flt.require_skills):
        return None
    clauses, params = [], {}
    if flt.source:
        clauses.append("p.source_id = (SELECT id FROM data_sources WHERE key = :source)")
        params["source"] = flt.source
    if flt.role:
        clauses.append("p.metadata -> 'roles' ? :role")
        params["role"] = flt.role
    if flt.require_skills:
        clauses.append("jsonb_array_length(p.metadata -> 'skills') > 0")
    with get_engine().connect() as conn:
        ids = conn.execute(text(f"SELECT id FROM rag_passages p WHERE {' AND '.join(clauses)}"), params)
        return np.fromiter((r[0] for r in ids), dtype=np.int64)


def semantic_search(query: str, k: int, flt: PassageFilter):
    faiss_store, _ = _stores()
    return faiss_store.search(encode_query(query), k, allowed_ids=flt.allowed_ids())


def keyword_search(query: str, k: int, flt: PassageFilter):
    _, bm25 = _stores()
    return bm25.search(query, k, allowed_ids=flt.allowed_ids())


def index_info() -> dict:
    faiss_store, bm25 = _stores()
    return {"vector": faiss_store.manifest, "keyword": bm25.meta}
