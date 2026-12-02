"""Faithful re-implementation of the ORIGINAL project's skill extraction
(notebooks/original_analysis.ipynb), used as the evaluation baseline.

Two variants, exactly as in the notebook:

* ``comma_split``  cell 21: ``df['skills'].str.split(',')`` then ``str.strip()``.
  Each piece is what the original counted as a "skill".
* ``tfidf_terms``  cells 24–27: ``basic_clean`` (lower-case, regex, NLTK stop
  words) → spaCy lemmas → ``TfidfVectorizer()`` with default settings. The
  "skills" of a posting are its vocabulary terms with non-zero TF-IDF weight.
  With default settings (min_df=1) a term has non-zero weight in a document iff
  it occurs in it, so fitting on the distinct texts gives the same per-document
  term sets as the original fit on 386,493 duplicated rows.

To score them against canonical gold labels, each predicted string is mapped
through the taxonomy's token index (generous to the baseline: it gets synonym
normalisation it never had). Strings that map to no skill count as false
positives, because the original analysis counted them as skills.
"""

from __future__ import annotations

import re

import pandas as pd

from backend.nlp.skill_taxonomy import Taxonomy, get_taxonomy


def comma_split(skills_text: str) -> list[str]:
    if pd.isna(skills_text):
        return []
    return [s.strip() for s in str(skills_text).split(",")]


def _basic_clean(text: str, stop_words: set[str]) -> str:
    # Verbatim logic of the notebook's basic_clean().
    if pd.isna(text):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9+.\s,]", " ", text)
    tokens = re.split(r"[,\s]+", text)
    return " ".join([tok for tok in tokens if tok and tok not in stop_words])


def tfidf_terms(skills_texts: list[str]) -> list[list[str]]:
    """Per-document TF-IDF vocabulary terms, using the notebook's pipeline."""
    import spacy
    from nltk.corpus import stopwords
    from sklearn.feature_extraction.text import TfidfVectorizer

    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    stop_words = set(stopwords.words("english"))
    stage1 = [_basic_clean(t, stop_words) for t in skills_texts]
    cleaned = [" ".join(tok.lemma_ for tok in doc if tok.text.strip()) for doc in nlp.pipe(stage1)]
    vec = TfidfVectorizer()
    X = vec.fit_transform(cleaned)
    vocab = vec.get_feature_names_out()
    return [[vocab[j] for j in X[i].nonzero()[1]] for i in range(X.shape[0])]


def to_canonical(predictions: list[str], taxonomy: Taxonomy | None = None) -> tuple[set[str], list[str]]:
    """Map raw baseline strings to canonical skills; return (skills, unmapped strings)."""
    tax = taxonomy or get_taxonomy()
    mapped, unmapped = set(), []
    for p in predictions:
        name = tax.normalize_token(p) if p else None
        if name:
            mapped.add(name)
        elif p:
            unmapped.append(p)
    return mapped, unmapped
