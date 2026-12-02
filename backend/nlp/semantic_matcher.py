"""Semantic skill matching with Sentence Transformers.

Used for (a) the semantic layer of the hybrid extractor, which maps noun
phrases such as "distributed data processing frameworks" to canonical skills, and
(b) mapping free-form terms (from resumes or user input) to the taxonomy.

Each skill is represented by two embeddings: its name, and "name: description".
A phrase's score for a skill is the maximum cosine similarity over the two.
Skill embeddings are cached on disk, keyed by the taxonomy content and the model.
"""

from __future__ import annotations

import hashlib
import logging
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from backend.nlp.skill_taxonomy import Taxonomy, get_taxonomy

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_THRESHOLD = 0.75  # overridden by the value tuned on the dev split

# Hugging Face's Xet transfer protocol uses hosts that restricted networks often
# block; plain HTTPS downloads work everywhere.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

_MAX_PHRASE_TOKENS = 8


def configure_torch_threads() -> int:
    """Apply SKILLSCOPE_TORCH_THREADS (default: half the visible cores). Returns the thread count used."""
    import torch

    from backend.config import get_settings

    n = get_settings().torch_threads or max(1, (os.cpu_count() or 2) // 2)
    if torch.get_num_threads() != n:
        torch.set_num_threads(n)
    return n


@lru_cache
def load_model(name: str = DEFAULT_MODEL):
    from sentence_transformers import SentenceTransformer

    configure_torch_threads()
    logger.info("Loading sentence-transformer %s", name)
    return SentenceTransformer(name, device="cpu")


class SemanticSkillMatcher:
    def __init__(
        self,
        taxonomy: Taxonomy | None = None,
        model_name: str = DEFAULT_MODEL,
        cache_dir: Path | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self.taxonomy = taxonomy or get_taxonomy()
        self.model_name = model_name
        self.threshold = threshold
        self.cache_dir = cache_dir
        self._names = list(self.taxonomy.skills)
        self._matrix: np.ndarray | None = None
        self._nlp = None

    # ------------------------------------------------------------------ embeddings
    @property
    def model(self):
        return load_model(self.model_name)

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return np.asarray(
            self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                              show_progress_bar=False),
            dtype=np.float32,
        )

    def _cache_key(self) -> str:
        h = hashlib.sha256(self.model_name.encode())
        for e in self.taxonomy.skills.values():
            h.update(f"{e.name}\x1f{e.embedding_text}\x1e".encode())
        return h.hexdigest()[:16]

    @property
    def skill_matrix(self) -> np.ndarray:
        """Shape (2 * n_skills, dim): rows [names..., name+description...]."""
        if self._matrix is None:
            path = self.cache_dir / f"taxonomy_{self._cache_key()}.npy" if self.cache_dir else None
            if path and path.exists():
                self._matrix = np.load(path)
            else:
                names = self._names
                texts = names + [self.taxonomy.get(n).embedding_text for n in names]
                self._matrix = self.encode(texts)
                if path:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, self._matrix)
        return self._matrix

    # ------------------------------------------------------------------ matching
    def score_phrases(self, phrases: list[str]) -> tuple[list[str], np.ndarray]:
        """Best skill and its cosine similarity for each phrase."""
        if not phrases:
            return [], np.zeros(0, dtype=np.float32)
        sims = self.encode(phrases) @ self.skill_matrix.T
        n = len(self._names)
        per_skill = np.maximum(sims[:, :n], sims[:, n:])
        best = per_skill.argmax(axis=1)
        return [self._names[i] for i in best], per_skill[np.arange(len(phrases)), best]

    def match_terms(self, terms: list[str], threshold: float | None = None, top_k: int = 1):
        """Map free-form terms to canonical skills: list of [(skill, score), ...] per term."""
        thr = self.threshold if threshold is None else threshold
        if not terms:
            return []
        sims = self.encode(terms) @ self.skill_matrix.T
        n = len(self._names)
        per_skill = np.maximum(sims[:, :n], sims[:, n:])
        out = []
        for row in per_skill:
            idx = np.argsort(-row)[:top_k]
            out.append([(self._names[i], float(row[i])) for i in idx if row[i] >= thr])
        return out

    # ------------------------------------------------------------------ extractor layer
    @property
    def nlp(self):
        if self._nlp is None:
            from backend.preprocessing.cleaner import get_spacy

            self._nlp = get_spacy(parser=True)
        return self._nlp

    def candidate_phrases(self, text: str, exclude: list[tuple[int, int]]) -> list[tuple[int, int, str]]:
        doc = self.nlp(text)
        out = []
        for chunk in doc.noun_chunks:
            toks = [t for t in chunk if not (t.is_stop or t.is_punct or t.pos_ == "DET")]
            if not toks or len(toks) > _MAX_PHRASE_TOKENS:
                continue
            s, e = toks[0].idx, toks[-1].idx + len(toks[-1])
            if any(s < xe and e > xs for xs, xe in exclude):
                continue
            phrase = text[s:e]
            if len(phrase) < 3:
                continue
            out.append((s, e, phrase))
        return out

    def match_text(self, text: str, exclude: list[tuple[int, int]], threshold: float | None = None):
        thr = self.threshold if threshold is None else threshold
        cands = self.candidate_phrases(text, exclude)
        if not cands:
            return []
        skills, scores = self.score_phrases([c[2] for c in cands])
        return [
            (s, e, sk, float(sc))
            for (s, e, _), sk, sc in zip(cands, skills, scores)
            if sc >= thr
        ]
