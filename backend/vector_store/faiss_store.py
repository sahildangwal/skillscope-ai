"""FAISS vector store over passage embeddings.

Exact inner-product search (``IndexFlatIP``) on L2-normalised vectors, i.e.
cosine similarity. At this corpus size (~10^5 passages, 384 dims) exact search
takes milliseconds and has no approximation error. For much larger corpora the
same interface can wrap an IVF or HNSW index.

Filtered search (e.g. only passages from one source, role or date range) uses a
FAISS ``IDSelectorBatch``, so the k results are the best *within* the filter,
not a post-filtered subset of the global top-k.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

logger = logging.getLogger(__name__)

INDEX_FILE = "passages.faiss"
MANIFEST_FILE = "manifest.json"


@dataclass
class SearchHit:
    passage_id: int
    score: float


class FaissStore:
    def __init__(self, index: faiss.Index, manifest: dict) -> None:
        self.index = index
        self.manifest = manifest

    @property
    def size(self) -> int:
        return self.index.ntotal

    @classmethod
    def build(cls, ids: np.ndarray, vectors: np.ndarray, model_name: str) -> FaissStore:
        if len(ids) == 0:
            raise ValueError("no vectors to index")
        dim = vectors.shape[1]
        index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        index.add_with_ids(np.ascontiguousarray(vectors, dtype=np.float32), ids.astype(np.int64))
        manifest = {"model": model_name, "dim": dim, "count": int(len(ids)),
                    "metric": "inner_product (cosine on normalised vectors)",
                    "index_type": "IndexIDMap2(IndexFlatIP)",
                    "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
        return cls(index, manifest)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / (INDEX_FILE + ".tmp")
        faiss.write_index(self.index, str(tmp))
        tmp.replace(directory / INDEX_FILE)
        (directory / MANIFEST_FILE).write_text(json.dumps(self.manifest, indent=2))

    @classmethod
    def load(cls, directory: Path) -> FaissStore:
        index = faiss.read_index(str(directory / INDEX_FILE))
        manifest = json.loads((directory / MANIFEST_FILE).read_text())
        return cls(index, manifest)

    def search(self, query: np.ndarray, k: int = 10, allowed_ids: np.ndarray | None = None) -> list[SearchHit]:
        q = np.ascontiguousarray(np.atleast_2d(query), dtype=np.float32)
        params = None
        if allowed_ids is not None:
            if len(allowed_ids) == 0:
                return []
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(np.asarray(allowed_ids, dtype=np.int64)))
        scores, ids = self.index.search(q, k, params=params)
        return [SearchHit(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]
