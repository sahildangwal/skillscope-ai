"""Reusable text preprocessing.

Two levels, both kept in the database next to the raw text:

* ``normalize_text``  light normalisation that keeps the text human-readable
  (HTML removed, entities decoded, Unicode NFKC, whitespace collapsed). Skill
  extraction and citations run on this.
* ``TextCleaner.clean_many``  NLP-ready text: lower-cased, special characters
  removed, tokenised, lemmatised with spaCy and stop words removed (NLTK list).
  Used for keyword retrieval (BM25) and TF-IDF style analysis.
"""

from __future__ import annotations

import hashlib
import html
import logging
import re
import unicodedata
from collections.abc import Iterable, Iterator
from functools import lru_cache

logger = logging.getLogger(__name__)

_TAG = re.compile(r"<[^>]+>")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS = re.compile(r"\s+")
# Keep characters that carry meaning in technology names: C++, C#, .NET, Node.js, CI/CD.
_NON_TECH_CHARS = re.compile(r"[^a-z0-9+#./\s-]")


def normalize_text(text: str | None) -> str:
    """Readable normalisation: decode entities, strip HTML, NFKC, collapse whitespace."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = html.unescape(text)
    text = _TAG.sub(" ", text)
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL.sub(" ", text)
    return _WS.sub(" ", text).strip()


def content_hash(*parts: str | None) -> str:
    """Stable hash of a posting's text fields, used to de-duplicate documents."""
    joined = "\x1f".join(normalize_text(p) for p in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


@lru_cache
def _stopwords() -> frozenset[str]:
    try:
        from nltk.corpus import stopwords

        words = stopwords.words("english")
    except LookupError:
        # NLTK data not downloaded: fall back to spaCy's list rather than failing.
        from spacy.lang.en.stop_words import STOP_WORDS

        logger.warning("NLTK stopwords not installed; using spaCy stop words instead")
        words = STOP_WORDS
    # Keep words that are meaningful in skill phrases ("C", "R", "IT" are not stop words here).
    return frozenset(words) - {"it", "c", "r", "d", "s", "t"}


@lru_cache
def get_spacy(model: str = "en_core_web_sm", parser: bool = False):
    """Load spaCy once per process. The parser is only needed for noun chunks."""
    import spacy

    disable = ["ner"] if parser else ["ner", "parser"]
    return spacy.load(model, disable=disable)


# Technology tokens spaCy would otherwise split ("c#" -> "c", "#").
_SPECIAL_TOKENS = ("c#", "c++", "f#", ".net", "asp.net", "node.js", "vue.js", "next.js", "ci/cd")
# spaCy lemmatises "data" to "datum" (the reason "datum" tops the original notebook's
# TF-IDF ranking). In job postings "data" is a mass noun; keep it.
_LEMMA_OVERRIDES = {"data": "data"}


class TextCleaner:
    """Lemmatising cleaner for NLP features (batch-friendly)."""

    def __init__(self, batch_size: int = 256) -> None:
        from spacy.symbols import ORTH

        self.batch_size = batch_size
        self._nlp = get_spacy()
        for tok in _SPECIAL_TOKENS:
            self._nlp.tokenizer.add_special_case(tok, [{ORTH: tok}])
        self._stop = _stopwords()

    @staticmethod
    def pre_clean(text: str | None) -> str:
        text = normalize_text(text).lower()
        text = _NON_TECH_CHARS.sub(" ", text)
        return _WS.sub(" ", text).strip()

    def clean_many(self, texts: Iterable[str | None]) -> Iterator[str]:
        pre = (self.pre_clean(t) for t in texts)
        for doc in self._nlp.pipe(pre, batch_size=self.batch_size):
            tokens = []
            for tok in doc:
                if tok.is_space or tok.is_punct and tok.text not in {"+", "#"}:
                    continue
                lemma = _LEMMA_OVERRIDES.get(tok.lower_) or tok.lemma_.lower()
                if lemma not in _SPECIAL_TOKENS:
                    lemma = lemma.strip(".-/")
                if not lemma or lemma in self._stop:
                    continue
                tokens.append(lemma)
            yield " ".join(tokens)

    def clean(self, text: str | None) -> str:
        return next(self.clean_many([text]))
