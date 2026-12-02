"""Cross-encoder reranking. A cross-encoder reads the query and passage together,
which is more accurate than comparing two independent embeddings, but too slow
to run over the whole corpus, so it only reorders the fused top candidates."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from backend.config import get_settings

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


@lru_cache
def _model():
    from sentence_transformers import CrossEncoder

    from backend.nlp.semantic_matcher import configure_torch_threads

    configure_torch_threads()
    return CrossEncoder(get_settings().reranker_model, device="cpu")


def rerank(query: str, passages: list[str]) -> np.ndarray:
    """Relevance probability (sigmoid of the cross-encoder logit) per passage."""
    if not passages:
        return np.zeros(0)
    logits = np.asarray(_model().predict([(query, p) for p in passages], batch_size=32, show_progress_bar=False))
    return 1.0 / (1.0 + np.exp(-logits))
