"""Resumable batch embedding of retrieval passages.

Vectors are written as numbered shard files (``ids`` + float16 ``vectors``)
under ``data/embeddings/<model-slug>/shards``. A shard is written atomically
(temp file + rename) *before* its passages are marked ``embedded_at`` in the
database, so an interruption can at worst re-embed one batch. Duplicate ids
across shards are resolved when the index is built (latest shard wins).
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import psycopg

from backend.config import get_settings
from backend.database.connection import psycopg_dsn

logger = logging.getLogger(__name__)

Encoder = Callable[[list[str]], np.ndarray]


def model_dir(model_name: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "__", model_name)
    return get_settings().embeddings_dir / slug


def default_encoder(model_name: str) -> Encoder:
    from backend.nlp.semantic_matcher import load_model

    model = load_model(model_name)

    def encode(texts: list[str]) -> np.ndarray:
        return np.asarray(model.encode(texts, batch_size=128, normalize_embeddings=True,
                                       show_progress_bar=False), dtype=np.float32)

    return encode


def embed_pending(
    model_name: str,
    encoder: Encoder | None = None,
    batch_size: int = 2048,
    max_batches: int | None = None,
) -> dict:
    encoder = encoder or default_encoder(model_name)
    shard_dir = model_dir(model_name) / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    done, batches, t0 = 0, 0, time.monotonic()
    with psycopg.connect(psycopg_dsn()) as conn:
        remaining = conn.execute(
            """SELECT count(*) FROM rag_passages
               WHERE embedded_at IS NULL OR embedding_model IS DISTINCT FROM %s""", (model_name,)
        ).fetchone()[0]
        logger.info("Embedding %s passages with %s", f"{remaining:,}", model_name)
        while max_batches is None or batches < max_batches:
            rows = conn.execute(
                """SELECT id, text FROM rag_passages
                   WHERE embedded_at IS NULL OR embedding_model IS DISTINCT FROM %s
                   ORDER BY id LIMIT %s""",
                (model_name, batch_size),
            ).fetchall()
            if not rows:
                break
            ids = np.array([r[0] for r in rows], dtype=np.int64)
            vecs = encoder([r[1] for r in rows])
            if vecs.shape[0] != len(ids):
                raise RuntimeError("encoder returned the wrong number of vectors")
            path = shard_dir / f"shard_{ids[0]:012d}_{ids[-1]:012d}.npz"
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, ids=ids, vectors=vecs.astype(np.float16))
            os.replace(tmp, path)
            conn.execute(
                """UPDATE rag_passages SET embedded_at = now(), embedding_model = %s
                   WHERE id = ANY(%s)""",
                (model_name, ids.tolist()),
            )
            conn.commit()
            done += len(ids)
            batches += 1
            rate = done / max(time.monotonic() - t0, 1e-9)
            logger.info("  embedded %s / %s (%.0f passages/s)", f"{done:,}", f"{remaining:,}", rate)
    return {"embedded": done, "batches": batches, "seconds": round(time.monotonic() - t0, 1)}


def load_shards(model_name: str) -> tuple[np.ndarray, np.ndarray]:
    """All embedded (ids, float32 vectors); later shards override earlier ones."""
    shard_dir = model_dir(model_name) / "shards"
    ids_parts, vec_parts = [], []
    for f in sorted(shard_dir.glob("shard_*.npz"), key=lambda p: p.stat().st_mtime):
        if f.name.endswith(".tmp.npz"):
            continue
        with np.load(f) as z:
            ids_parts.append(z["ids"])
            vec_parts.append(z["vectors"])
    if not ids_parts:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
    ids = np.concatenate(ids_parts)
    vecs = np.concatenate(vec_parts).astype(np.float32)
    # Keep the LAST occurrence of each id.
    _, last = np.unique(ids[::-1], return_index=True)
    keep = np.sort(len(ids) - 1 - last)
    return ids[keep], vecs[keep]
