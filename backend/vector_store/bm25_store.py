"""BM25 keyword index over passages, implemented on a sparse matrix.

Passages are indexed on their cleaned text (lemmatised, stop words removed by
the same TextCleaner used for queries), so "pipelines" matches "pipeline".
Tokens keep technology symbols (c++, c#, node.js).

Scores use Okapi BM25:
    idf(t)    = ln(1 + (N - df + 0.5) / (df + 0.5))
    w(t, d)   = idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))
The weight matrix is precomputed, so a query is a sparse column sum.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from backend.preprocessing.cleaner import TextCleaner

MATRIX_FILE = "bm25_weights.npz"
META_FILE = "bm25_meta.json"
IDS_FILE = "bm25_ids.npy"


@dataclass
class KeywordHit:
    passage_id: int
    score: float


class BM25Store:
    def __init__(self, weights: sp.csc_matrix, ids: np.ndarray, vocabulary: dict[str, int], meta: dict):
        self.weights = weights
        self.ids = ids
        self.vocabulary = vocabulary
        self.meta = meta
        self._row_of = {int(i): r for r, i in enumerate(ids)}
        self._cleaner: TextCleaner | None = None

    @property
    def size(self) -> int:
        return len(self.ids)

    @classmethod
    def build(cls, ids: np.ndarray, cleaned_texts: list[str], k1: float = 1.5, b: float = 0.75) -> BM25Store:
        vec = CountVectorizer(token_pattern=r"[^\s]+", lowercase=False, dtype=np.float32)
        tf = vec.fit_transform(cleaned_texts).tocsr()
        n_docs = tf.shape[0]
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = float(doc_len.mean()) if n_docs else 0.0
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        # Per-entry BM25 term weight.
        row_norm = (k1 * (1 - b + b * doc_len / max(avgdl, 1e-9))).astype(np.float32)
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        data = tf.data * (k1 + 1) / (tf.data + row_norm[rows]) * idf[tf.indices]
        weights = sp.csr_matrix((data.astype(np.float32), tf.indices, tf.indptr), shape=tf.shape).tocsc()
        meta = {"documents": n_docs, "vocabulary": len(vec.vocabulary_), "k1": k1, "b": b,
                "avgdl": round(avgdl, 2), "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
        return cls(weights, np.asarray(ids, dtype=np.int64), {k: int(v) for k, v in vec.vocabulary_.items()}, meta)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        sp.save_npz(directory / MATRIX_FILE, self.weights)
        np.save(directory / IDS_FILE, self.ids)
        (directory / META_FILE).write_text(json.dumps({"meta": self.meta, "vocabulary": self.vocabulary}))

    @classmethod
    def load(cls, directory: Path) -> BM25Store:
        weights = sp.load_npz(directory / MATRIX_FILE).tocsc()
        ids = np.load(directory / IDS_FILE)
        data = json.loads((directory / META_FILE).read_text())
        return cls(weights, ids, data["vocabulary"], data["meta"])

    def query_terms(self, query: str) -> list[str]:
        if self._cleaner is None:
            self._cleaner = TextCleaner()
        return [t for t in self._cleaner.clean(query).split() if t in self.vocabulary]

    def search(self, query: str, k: int = 10, allowed_ids: np.ndarray | None = None) -> list[KeywordHit]:
        terms = self.query_terms(query)
        if not terms:
            return []
        cols = [self.vocabulary[t] for t in terms]
        scores = np.asarray(self.weights[:, cols].sum(axis=1)).ravel()
        if allowed_ids is not None:
            mask = np.zeros(len(self.ids), dtype=bool)
            rows = [self._row_of[i] for i in np.asarray(allowed_ids).tolist() if i in self._row_of]
            mask[rows] = True
            scores = np.where(mask, scores, 0.0)
        k = min(k, int((scores > 0).sum()))
        if k == 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [KeywordHit(int(self.ids[r]), float(scores[r])) for r in top]
