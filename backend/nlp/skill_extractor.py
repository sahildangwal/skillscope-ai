"""Hybrid skill extraction.

Three layers, each recorded as the ``method`` of a match:

1. ``rule``      Dictionary matching of taxonomy aliases (case-insensitive) with
                 technology-aware word boundaries ("C" does not match inside
                 "C++", ".NET" not inside "ASP.NET"), longest match first, plural
                 forms for concept skills ("data pipelines").
2. ``context``   Surface forms that are ambiguous in ordinary English ("Java",
                 "Go", "R", "Spark", "Swift", "Excel") are matched case-sensitively
                 and kept only when spaCy and the surrounding text show a
                 technical context: the token must not be tagged as a verb or
                 adjective, and a technology cue word or another technical skill
                 must occur nearby. Single letters (R, C) need a programming cue.
3. ``semantic``  Noun phrases not covered by layers 1–2 are embedded with a
                 Sentence Transformer and matched to the nearest canonical skill
                 if cosine similarity clears a threshold tuned on the dev split.

Every match keeps its character span and evidence text, so results can be cited.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from backend.nlp.skill_taxonomy import Taxonomy, get_taxonomy, normalize_alias

RULE_CONFIDENCE = 0.95
CONTEXT_CONFIDENCE = 0.85

# Categories whose skills count as technical context for an ambiguous term.
TECH_CATEGORY_KEYS = frozenset(
    {"programming", "web", "mobile", "data_eng", "ai_ml", "data_sci", "bi", "databases",
     "cloud", "devops", "testing", "os", "security", "se"}
)
CUE_LEMMAS = frozenset(
    {"program", "programming", "language", "languages", "code", "coding", "script",
     "scripting", "develop", "developer", "development", "framework", "library",
     "software", "stack", "proficiency", "proficient", "technology", "tool",
     "platform", "engineer", "engineering", "application", "app", "server",
     "backend", "frontend", "web", "api", "sdk", "statistical", "spreadsheet",
     "analytics", "data", "query", "database", "cloud", "devops", "automation",
     "e.g.", "experience", "knowledge"}
)
STRICT_CUES = frozenset(
    {"program", "programming", "language", "languages", "statistical", "scripting",
     "code", "coding", "e.g.", "python", "sql"}
)
NEGATIVE_NEXT = {"Java": {"coffee", "island", "sea", "bean"}}
POS_REJECT = frozenset({"VERB", "AUX", "ADJ", "ADV", "ADP", "DET", "PRON", "CCONJ", "SCONJ"})
CONTEXT_WINDOW = 8
STRICT_WINDOW = 6


@dataclass(frozen=True)
class SkillMatch:
    skill: str
    category: str
    method: str  # rule | context | semantic
    confidence: float
    start: int
    end: int
    text: str
    field: str | None = None


def _boundary_pattern(alias: str, plural: bool) -> str:
    words = [re.escape(w) for w in alias.split(" ")]
    body = r"\s+".join(words)
    if plural and alias[-1].isalpha() and not alias.endswith("s"):
        body += r"(?:s|es)?"
    return body


class RuleMatcher:
    """Layer 1: alias dictionary matching on normalised text, plus exact-case
    forms (e.g. "IT support") matched on the original text."""

    def __init__(self, taxonomy: Taxonomy) -> None:
        self.taxonomy = taxonomy
        plural_aliases = {a for e in taxonomy.skills.values() if e.concept for a in e.aliases}
        aliases = sorted(taxonomy.alias_index, key=len, reverse=True)
        alternation = "|".join(_boundary_pattern(a, a in plural_aliases) for a in aliases)
        self._regex = re.compile(rf"(?<![a-z0-9+#])(?:{alternation})(?![a-z0-9+#])")
        self._cs_forms = {f: e.name for e in taxonomy.skills.values() for f in e.case_sensitive}
        self._cs_regex = (
            re.compile(
                r"(?<![A-Za-z0-9+#])("
                + "|".join(re.escape(f) for f in sorted(self._cs_forms, key=len, reverse=True))
                + r")(?:s)?(?![A-Za-z0-9+#])"
            )
            if self._cs_forms
            else None
        )

    def _lookup(self, matched: str) -> str | None:
        norm = normalize_alias(matched)
        idx = self.taxonomy.alias_index
        for cand in (norm, norm[:-1], norm[:-2]):
            if cand in idx:
                return idx[cand]
        return None

    def find(self, text: str) -> list[tuple[int, int, str]]:
        # Same length as the input, so offsets map back to the original text.
        norm = re.sub(r"[-/_]", " ", text.lower())
        hits = []
        for m in self._regex.finditer(norm):
            skill = self._lookup(m.group(0))
            if skill:
                hits.append((m.start(), m.end(), skill))
        if self._cs_regex is not None:
            hits += [(m.start(), m.end(), self._cs_forms[m.group(1)]) for m in self._cs_regex.finditer(text)]
        # Resolve overlaps between the two passes: longest span wins.
        out: list[tuple[int, int, str]] = []
        for h in sorted(hits, key=lambda h: (-(h[1] - h[0]), h[0])):
            if not _overlaps(h[:2], [(s, e) for s, e, _ in out]):
                out.append(h)
        return sorted(out)


class ContextResolver:
    """Layer 2: validates case-sensitive ambiguous surface forms with spaCy."""

    def __init__(self, taxonomy: Taxonomy) -> None:
        self.taxonomy = taxonomy
        self.form_to_skill = {f: e.name for e in taxonomy.skills.values() for f in e.ambiguous}
        forms = sorted(self.form_to_skill, key=len, reverse=True)
        self._regex = re.compile(
            r"(?<![A-Za-z0-9+#])(" + "|".join(re.escape(f) for f in forms) + r")"
            r"(?![A-Za-z0-9+#&'\-]|\.[A-Za-z0-9])"
        )
        self._nlp = None

    @property
    def nlp(self):
        if self._nlp is None:
            from backend.preprocessing.cleaner import get_spacy

            self._nlp = get_spacy()
        return self._nlp

    def candidates(self, text: str) -> list[tuple[int, int, str]]:
        return [(m.start(), m.end(), self.form_to_skill[m.group(1)]) for m in self._regex.finditer(text)]

    def validate(
        self, text: str, cands: list[tuple[int, int, str]], confirmed: list[tuple[int, int, str]]
    ) -> list[tuple[int, int, str]]:
        if not cands:
            return []
        doc = self.nlp(text)
        tech_spans = [
            (s, e) for s, e, sk in confirmed
            if self.taxonomy.get(sk).category_key in TECH_CATEGORY_KEYS
        ]
        kept = []
        for start, end, skill in cands:
            span = doc.char_span(start, end, alignment_mode="expand")
            if span is None or not len(span):
                continue
            tok = span[0]
            if tok.pos_ in POS_REJECT:
                continue
            nxt = doc[span.end].lower_ if span.end < len(doc) else ""
            if nxt in NEGATIVE_NEXT.get(text[start:end], ()):
                continue
            strict = (end - start) == 1
            window = STRICT_WINDOW if strict else CONTEXT_WINDOW
            cues = STRICT_CUES if strict else CUE_LEMMAS
            lo, hi = max(0, span.start - window), min(len(doc), span.end + window)
            neighbourhood = doc[lo:hi]
            has_cue = any(t.lemma_.lower() in cues or t.lower_ in cues for t in neighbourhood)
            n_lo, n_hi = neighbourhood.start_char, neighbourhood.end_char
            near = [
                (s, e) for s, e in tech_spans
                if s < n_hi and e > n_lo and not (s == start and e == end)
            ]
            if strict:
                near = [
                    (s, e) for s, e, sk in confirmed
                    if s < n_hi and e > n_lo and self.taxonomy.get(sk).category_key == "programming"
                ]
            if has_cue or near:
                kept.append((start, end, skill))
        return kept


    def validate_named(self, text: str, cands: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
        """Looser check for short questions, where people name a skill directly ("How common is Excel?"):
        no cue word is needed, but the form must still be a noun-like token in its case-sensitive form and
        not one of the single letters (R, C), which stay strict."""
        if not cands:
            return []
        doc = self.nlp(text)
        kept = []
        for start, end, skill in cands:
            if end - start == 1:
                continue
            span = doc.char_span(start, end, alignment_mode="expand")
            if span is None or not len(span) or span[0].pos_ in POS_REJECT:
                continue
            nxt = doc[span.end].lower_ if span.end < len(doc) else ""
            if nxt in NEGATIVE_NEXT.get(text[start:end], ()):
                continue
            kept.append((start, end, skill))
        return kept


def _overlaps(a: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    return any(a[0] < e and a[1] > s for s, e in spans)


class HybridSkillExtractor:
    def __init__(
        self,
        taxonomy: Taxonomy | None = None,
        use_context: bool = True,
        semantic_matcher=None,
        semantic_threshold: float | None = None,
    ) -> None:
        self.taxonomy = taxonomy or get_taxonomy()
        self.rules = RuleMatcher(self.taxonomy)
        self.context = ContextResolver(self.taxonomy) if use_context else None
        self.semantic = semantic_matcher
        self.semantic_threshold = semantic_threshold

    def extract(self, text: str | None, field: str | None = None) -> list[SkillMatch]:
        if not text:
            return []
        rule_hits = self.rules.find(text)
        accepted: list[tuple[int, int, str, str, float]] = [
            (s, e, sk, "rule", RULE_CONFIDENCE) for s, e, sk in rule_hits
        ]
        if self.context is not None:
            spans = [(s, e) for s, e, _ in rule_hits]
            cands = [c for c in self.context.candidates(text) if not _overlaps(c[:2], spans)]
            for s, e, sk in self.context.validate(text, cands, rule_hits):
                accepted.append((s, e, sk, "context", CONTEXT_CONFIDENCE))
        if self.semantic is not None:
            spans = [(a[0], a[1]) for a in accepted]
            for s, e, sk, score in self.semantic.match_text(text, exclude=spans, threshold=self.semantic_threshold):
                accepted.append((s, e, sk, "semantic", float(score)))

        return [
            SkillMatch(
                skill=sk,
                category=self.taxonomy.get(sk).category,
                method=method,
                confidence=round(conf, 4),
                start=s,
                end=e,
                text=text[s:e],
                field=field,
            )
            for s, e, sk, method, conf in sorted(accepted)
        ]

    def extract_fields(self, fields: Mapping[str, str | None]) -> list[SkillMatch]:
        out: list[SkillMatch] = []
        for name, text in fields.items():
            out.extend(self.extract(text, field=name))
        return out

    def skills(self, text: str | None) -> set[str]:
        return {m.skill for m in self.extract(text)}

    @staticmethod
    def best_per_skill(matches: list[SkillMatch]) -> dict[str, SkillMatch]:
        """One match per skill (highest confidence), for storage and display."""
        best: dict[str, SkillMatch] = {}
        for m in matches:
            if m.skill not in best or m.confidence > best[m.skill].confidence:
                best[m.skill] = m
        return best
