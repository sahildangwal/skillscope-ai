"""Build the retrieval infrastructure end to end.

    python -m backend.embeddings.indexing passages   # create passages for new documents
    python -m backend.embeddings.indexing embed      # embed pending passages (resumable)
    python -m backend.embeddings.indexing index      # build FAISS + BM25 indexes from shards/DB
    python -m backend.embeddings.indexing all
    python -m backend.embeddings.indexing status

Every step is incremental: re-running after new data is ingested only builds
passages for new documents and embeds new passages. Indexes are rebuilt from
the stored vectors in seconds.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import psycopg

from backend.config import get_settings
from backend.database.connection import psycopg_dsn
from backend.embeddings.generator import embed_pending, load_shards, model_dir
from backend.embeddings.passages import build_passages
from backend.vector_store.bm25_store import BM25Store
from backend.vector_store.faiss_store import FaissStore

logger = logging.getLogger(__name__)


def index_dir():
    return model_dir(get_settings().embedding_model) / "index"


def bm25_dir():
    return get_settings().embeddings_dir / "bm25"


def build_indexes() -> dict:
    model = get_settings().embedding_model
    t0 = time.monotonic()
    with psycopg.connect(psycopg_dsn()) as conn:
        valid = {r[0] for r in conn.execute(
            "SELECT id FROM rag_passages WHERE embedding_model = %s AND embedded_at IS NOT NULL", (model,))}
        bm25_rows = conn.execute("SELECT id, coalesce(text_clean, '') FROM rag_passages ORDER BY id").fetchall()
    ids, vecs = load_shards(model)
    keep = np.isin(ids, np.fromiter(valid, dtype=np.int64, count=len(valid)))
    dropped = int((~keep).sum())  # vectors of passages deleted since they were embedded
    ids, vecs = ids[keep], vecs[keep]
    missing = len(valid) - len(ids)
    if missing:
        raise RuntimeError(f"{missing} passages are marked embedded but have no stored vector; "
                           "re-run `embed` after resetting them")
    store = FaissStore.build(ids, vecs, model)
    store.save(index_dir())
    bm25 = BM25Store.build(np.array([r[0] for r in bm25_rows]), [r[1] for r in bm25_rows])
    bm25.save(bm25_dir())
    return {"faiss_vectors": store.size, "stale_vectors_dropped": dropped, "bm25_documents": bm25.size,
            "bm25_vocabulary": bm25.meta["vocabulary"], "seconds": round(time.monotonic() - t0, 1)}


def status() -> dict:
    model = get_settings().embedding_model
    with psycopg.connect(psycopg_dsn()) as conn:
        total, embedded = conn.execute(
            """SELECT count(*), count(*) FILTER (WHERE embedding_model = %s AND embedded_at IS NOT NULL)
               FROM rag_passages""", (model,)).fetchone()
        by_source = dict(conn.execute(
            """SELECT s.key, count(*) FROM rag_passages p JOIN data_sources s ON s.id = p.source_id
               GROUP BY 1""").fetchall())
        docs_without = conn.execute(
            """SELECT count(*) FROM job_documents d WHERE d.extracted_at IS NOT NULL
               AND NOT EXISTS (SELECT 1 FROM rag_passages p WHERE p.document_id = d.id)""").fetchone()[0]
    manifest_path = index_dir() / "manifest.json"
    return {"model": model, "passages": total, "passages_by_source": by_source, "embedded": embedded,
            "pending": total - embedded, "documents_without_passages": docs_without,
            "faiss_index": json.loads(manifest_path.read_text()) if manifest_path.exists() else None}


def main() -> None:
    from backend.logging_config import configure_logging

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["passages", "embed", "index", "all", "status"])
    parser.add_argument("--rebuild", action="store_true", help="passages: delete and rebuild all")
    parser.add_argument("--batch-size", type=int, default=2048)
    args = parser.parse_args()
    configure_logging(get_settings().log_level)
    model = get_settings().embedding_model
    if args.cmd in ("passages", "all"):
        print("passages:", build_passages(rebuild=args.rebuild))
    if args.cmd in ("embed", "all"):
        print("embed:", embed_pending(model, batch_size=args.batch_size))
    if args.cmd in ("index", "all"):
        print("index:", build_indexes())
    if args.cmd == "status":
        print(json.dumps(status(), indent=2))


if __name__ == "__main__":
    main()
