"""Understand a question: entities, dataset, intent, and follow-ups.

Deterministic and rule-based on purpose: which numbers get computed must be
reproducible and testable, so the LLM is never asked to choose the analysis.
It is only used (optionally) to paraphrase the query for retrieval.

Recognised:
* skills       via the hybrid skill extractor (taxonomy aliases + context rules)
* roles        via role-name patterns ("data engineer(s)", "data engineering",
               "machine learning jobs"); unknown roles ("AI engineer") are mapped
               to the most similar known role by sentence embeddings, with a note
* categories   ("programming languages", "cloud", "databases", ...)
* dataset      explicit ("original", "synthetic", "real") or by role availability
* years        four-digit years, checked against each dataset's coverage
* intent       compare_roles · skill_trend · trend_overview · associated ·
               compare_skills · skill_demand · top_skills
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from sqlalchemy import text

from backend.database.connection import get_engine
from backend.nlp.skill_extractor import HybridSkillExtractor
from backend.nlp.skill_taxonomy import get_taxonomy

ROLE_SUBSTITUTE_MIN = 0.70
ROLE_SUBSTITUTE_MARGIN = 0.03
REAL = "lukebarousse_data_jobs"
ORIGINAL = "kaggle_job_descriptions"

_FIELD = {"engineer": ["engineering"], "developer": ["development"], "scientist": ["science"],
          "analyst": ["analysis", "analytics"], "administrator": ["administration"],
          "architect": ["architecture"], "designer": ["design"], "tester": ["testing"]}
_JOB_NOUNS = r"(?:jobs?|roles?|positions?|postings?|job descriptions?|openings?|vacancies|careers?|hiring|work)"
_ROLE_SUFFIX = r"(engineers?|developers?|scientists?|analysts?|architects?|administrators?|designers?|testers?|specialists?|managers?)"

CATEGORY_WORDS = {
    r"programming languages?|languages": "Programming Languages",
    r"\bcloud\b": "Cloud Platforms",
    r"databases?": "Databases",
    r"devops|infrastructure": "DevOps & Infrastructure",
    r"\bbi\b|business intelligence|visuali[sz]ation tools|analyst tools": "Business Intelligence & Analyst Tools",
    r"data engineering tools|big data tools": "Data Engineering",
    r"\bframeworks?\b|web technolog": "Web Development",
    r"security|cybersecurity": "Cybersecurity",
    r"ai technolog|ml technolog|ai/ml|machine learning (?:tools|technolog|librar|frameworks)": "AI & Machine Learning",
}
TREND = re.compile(r"\b(chang|trend|grow|growth|grew|declin|emerg|evolv|ris(e|ing)|fall|fell|drop|popular|over time|"
                   r"increas|decreas|shift|between (?:19|20)\d\d)", re.I)
DOWN = re.compile(r"\b(declin|fall|fell|drop|decreas|shrink|losing|lost)", re.I)
UP = re.compile(r"\b(emerg|grow|grew|ris(e|ing)|increas|gain|hot)", re.I)
ASSOC = re.compile(r"\b(associated|alongside|together|along with|combined|co-?occur|go(?:es)? with|paired|accompan|"
                   r"related to|complement)", re.I)
MARKET = re.compile(r"\b(skills?|jobs?|roles?|positions?|postings?|technolog|tools?|demand|market|hiring|employ|"
                    r"careers?|requir|learn|languages?|frameworks?|certific|stack|vacanc|recruit)", re.I)
FOLLOW_UP = re.compile(r"^\s*(and|what about|how about|same for|what of|and for|for|compared? to|instead|"
                       r"what about for|now)\b", re.I)


@dataclass
class ParsedQuery:
    text: str
    skills: list[str] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    source: str = REAL
    years: list[int] = field(default_factory=list)
    intent: str = "top_skills"
    direction: str | None = None  # "emerging" / "declining" for trend overviews
    notes: list[str] = field(default_factory=list)  # limitations and substitutions to tell the user
    inherited: list[str] = field(default_factory=list)  # entity types carried over from history
    unmatched_role: str | None = None
    role_unresolved: bool = False  # asked about a role the data does not have
    role_suggestions: list[str] = field(default_factory=list)
    in_scope: bool = True  # False: no role, skill, category or job-market wording

    def entities(self) -> dict:
        return {"skills": self.skills, "roles": self.roles, "categories": self.categories,
                "source": self.source, "years": self.years}


# ---------------------------------------------------------------------------- catalogue


@dataclass
class RoleCatalog:
    roles: dict[str, dict[str, int]]  # role -> {source: postings}
    patterns: list[tuple[re.Pattern, str]]

    def sources_for(self, role: str) -> dict[str, int]:
        return self.roles.get(role, {})


@lru_cache
def role_catalog() -> RoleCatalog:
    with get_engine().connect() as conn:
        rows = conn.execute(text(
            """SELECT r.name, s.key, count(*) FROM job_postings p JOIN job_roles r ON r.id = p.role_id
               JOIN data_sources s ON s.id = p.source_id
               WHERE s.key <> :orig OR p.is_it_original GROUP BY 1, 2"""), {"orig": ORIGINAL}).all()
    roles: dict[str, dict[str, int]] = {}
    for name, src, n in rows:
        roles.setdefault(name, {})[src] = n
    pats: list[tuple[str, str]] = []
    for name in roles:
        low = name.lower()
        words = low.split()
        pats.append((re.escape(low) + r"s?", name))
        if words[-1] in _FIELD and len(words) > 1:
            stem = " ".join(words[:-1])
            for f in _FIELD[words[-1]]:
                pats.append((re.escape(f"{stem} {f}"), name))
            # "machine learning jobs", "data positions" style
            pats.append((re.escape(stem) + r"\s+" + _JOB_NOUNS, name))
    # Longest first so "senior data engineer" beats "data engineer".
    pats.sort(key=lambda p: -len(p[0]))
    compiled = [(re.compile(r"(?<![a-z])" + p + r"(?![a-z])", re.I), n) for p, n in pats]
    return RoleCatalog(roles, compiled)


@lru_cache
def _role_vectors() -> tuple[list[str], np.ndarray]:
    from backend.vector_store.service import encode_query

    names = sorted(role_catalog().roles)
    return names, np.vstack([encode_query(n) for n in names])


def nearest_roles(phrase: str, k: int = 3) -> list[tuple[str, float]]:
    from backend.vector_store.service import encode_query

    names, mat = _role_vectors()
    sims = (mat @ encode_query(phrase).T).ravel()
    idx = np.argsort(-sims)[:k]
    return [(names[i], float(sims[i])) for i in idx]


@lru_cache
def _extractor() -> HybridSkillExtractor:
    return HybridSkillExtractor(get_taxonomy())


# ---------------------------------------------------------------------------- parsing


def _find_roles(q: str) -> tuple[list[str], list[tuple[int, int]]]:
    first_pos: dict[str, int] = {}
    spans: list[tuple[int, int]] = []
    for pat, name in role_catalog().patterns:
        for m in pat.finditer(q):
            if any(m.start() < e and m.end() > s for s, e in spans):
                continue
            spans.append((m.start(), m.end()))
            first_pos.setdefault(name, m.start())
    return sorted(first_pos, key=first_pos.get), spans


_STOP_LEAD = {"the", "a", "an", "for", "of", "and", "between", "are", "is", "to", "as", "in", "on", "with",
              "what", "which", "how", "do", "does", "become", "being", "be", "most", "common", "skills"}


# "What skills does a pastry chef need?", "Which skills do airline pilots require?": an occupation that is not a
# known role and has no tech suffix (engineer, analyst, ...).
_NEEDS_PHRASE = re.compile(r"\b(?:does|do|would|should)\s+(?:an?\s+|the\s+)?((?:[A-Za-z+#./-]+\s){0,2}[A-Za-z+#./-]+)\s+"
                           r"(?:need|require|use|have|know|learn)\b", re.I)
_NOT_OCCUPATIONS = {"i", "you", "we", "they", "he", "she", "it", "people", "employers", "companies", "jobs",
                    "postings", "roles", "recruiters", "most", "skills", "candidates", "beginners", "students",
                    "freshers", "graduates", "these", "those", "both", "all", "employers", "firms", "teams"}


def _occupation_phrase(q: str, spans: list[tuple[int, int]]) -> tuple[str, tuple[int, int]] | None:
    m = _NEEDS_PHRASE.search(q)
    if not m or any(m.start(1) < e and m.end(1) > s for s, e in spans):
        return None
    phrase = m.group(1).strip()
    if phrase.lower() in _NOT_OCCUPATIONS or phrase.split()[0].lower() in _NOT_OCCUPATIONS or len(phrase) < 3:
        return None
    if _extractor().extract(phrase):  # "Python users" names a skill, not an occupation
        return None
    return phrase, (m.start(1), m.end(1))


def _unknown_role_phrase(q: str, spans: list[tuple[int, int]]) -> tuple[str, tuple[int, int]] | None:
    """A role-like phrase ("AI engineer", "prompt engineers") that matched no known role."""
    for m in re.finditer(r"\b((?:[A-Za-z+#./-]+\s){1,2})" + _ROLE_SUFFIX + r"\b", q, re.I):
        if any(m.start() < e and m.end() > s for s, e in spans):
            continue
        words = m.group(0).split()
        while words and words[0].lower() in _STOP_LEAD:
            words = words[1:]
        if len(words) >= 2:
            phrase = " ".join(words)
            start = m.end() - len(phrase)
            return phrase, (start, m.end())
    return None


def parse(question: str, history: list[dict] | None = None) -> ParsedQuery:
    q = question.strip()
    pq = ParsedQuery(text=q)
    tax = get_taxonomy()

    pq.roles, role_spans = _find_roles(q)
    found_unknown = (_unknown_role_phrase(q, role_spans) or _occupation_phrase(q, role_spans)) if not pq.roles else None
    if found_unknown:
        unknown, span = found_unknown
        role_spans.append(span)  # "AI" in "AI engineer" is part of the role, not a skill
        best = nearest_roles(unknown, 3)
        pq.unmatched_role = unknown
        pq.role_suggestions = [n for n, _ in best]
        # Substitute only on a strong, unambiguous match (scores from all-MiniLM-L6-v2;
        # e.g. "AI engineer" -> Machine Learning Engineer 0.73 vs 0.69 for the runner-up,
        # but "blockchain developer" -> Server Developer 0.69 is not a real equivalent).
        if best and best[0][1] >= ROLE_SUBSTITUTE_MIN and best[0][1] - best[1][1] >= ROLE_SUBSTITUTE_MARGIN:
            pq.roles = [best[0][0]]
            others = ", ".join(n for n, _ in best[1:])
            pq.notes.append(f"There is no '{unknown}' role in the data. The closest role is "
                            f"**{best[0][0]}** (similar: {others}); results below are for that role.")
        else:
            pq.role_unresolved = True
            pq.notes.append(f"There is no '{unknown}' role in the data, and no role is close enough to stand in "
                            f"for it. The nearest roles are {', '.join(pq.role_suggestions)}.")

    ext = _extractor()
    found = [(m.start, m.end, m.skill) for m in ext.extract(q)]
    if ext.context is not None:  # questions name skills directly: "How common is Excel?" needs no cue word
        taken = [(s, e) for s, e, _ in found]
        extra = [c for c in ext.context.candidates(q) if not any(c[0] < e and c[1] > s for s, e in taken)]
        found += ext.context.validate_named(q, extra)
    for start, end, skill in sorted(found):
        if any(start < e and end > s for s, e in role_spans):
            continue  # "machine learning" inside "machine learning jobs" is the role, not a skill
        if skill not in pq.skills:
            pq.skills.append(skill)

    for pat, cat in CATEGORY_WORDS.items():
        if re.search(pat, q, re.I) and cat not in pq.categories:
            pq.categories.append(cat)
    # "cloud computing requirements": the concept skill names the category itself.
    if pq.categories:
        pq.skills = [s for s in pq.skills
                     if not (tax.get(s).concept and tax.get(s).category in pq.categories)]
    # "programming languages" is a category, never the skill "R"/"C" etc.
    pq.years = sorted({int(y) for y in re.findall(r"\b(19\d\d|20\d\d)\b", q)})

    _inherit(pq, history or [])
    _choose_source(pq)
    _choose_intent(pq)
    pq.in_scope = bool(pq.skills or pq.roles or pq.categories or pq.unmatched_role or MARKET.search(q))
    return pq


def _inherit(pq: ParsedQuery, history: list[dict]) -> None:
    prev = next((h.get("entities") for h in reversed(history) if h.get("role") == "user" and h.get("entities")), None)
    if not prev:
        return
    short = len(pq.text.split()) <= 7 or bool(FOLLOW_UP.match(pq.text))
    if not short:
        return
    if not pq.skills and prev.get("skills"):
        pq.skills = list(prev["skills"])
        pq.inherited.append("skills")
    # Roles carry over only when the question is otherwise empty ("and Java?").
    if not pq.roles and prev.get("roles") and "skills" in pq.inherited or (
            not pq.roles and prev.get("roles") and pq.skills and not pq.inherited):
        pq.roles = list(prev["roles"])
        pq.inherited.append("roles")
    if not pq.categories and prev.get("categories"):
        pq.categories = list(prev["categories"])
        pq.inherited.append("categories")


def _choose_source(pq: ParsedQuery) -> None:
    q = pq.text.lower()
    cat = role_catalog()
    if re.search(r"\b(original|synthetic|kaggle)\b", q):
        pq.source = ORIGINAL
    elif re.search(r"\b(real|data_jobs|2023 postings)\b", q):
        pq.source = REAL
    elif pq.roles and all(REAL not in cat.sources_for(r) for r in pq.roles):
        if all(ORIGINAL in cat.sources_for(r) for r in pq.roles):
            pq.source = ORIGINAL
            pq.notes.append("These roles exist only in the original (synthetic) dataset, so the answer uses it.")
    missing = [r for r in pq.roles if pq.source not in cat.sources_for(r)]
    if missing:
        pq.notes.append(f"Not in the selected dataset: {', '.join(missing)}.")
        pq.roles = [r for r in pq.roles if r not in missing]
    if pq.years:
        cover = {REAL: (2023, 2023), ORIGINAL: (2021, 2023)}[pq.source]
        outside = [y for y in pq.years if not cover[0] <= y <= cover[1]]
        if pq.source == REAL and any(y < 2023 for y in pq.years):
            pq.notes.append("The real postings cover 2023 only, so changes before 2023 cannot be measured from them. "
                            "The original dataset spans Sep 2021 to Sep 2023 but is synthetic, with no real change "
                            "over time. The trend below is month-by-month within 2023.")
        elif outside:
            pq.notes.append(f"The selected dataset does not cover {', '.join(map(str, outside))}.")


def _choose_intent(pq: ParsedQuery) -> None:
    q = pq.text
    trend = bool(TREND.search(q))
    if DOWN.search(q) and not UP.search(q):
        pq.direction = "declining"
    elif UP.search(q) and not DOWN.search(q):
        pq.direction = "emerging"
    if len(pq.roles) >= 2:
        pq.intent = "compare_roles"
    elif trend and pq.skills:
        pq.intent = "skill_trend"
    elif trend:
        pq.intent = "trend_overview"
    elif pq.skills and ASSOC.search(q):
        pq.intent = "associated"
    elif len(pq.skills) >= 2:
        pq.intent = "compare_skills"
    elif len(pq.skills) == 1:
        pq.intent = "skill_demand"
    else:
        pq.intent = "top_skills"


def retrieval_queries(pq: ParsedQuery) -> list[str]:
    """Deterministic multi-query expansion used for retrieval (no LLM needed)."""
    out = [pq.text]
    if pq.roles or pq.skills:
        out.append(" ".join(pq.roles + pq.skills + pq.categories))
    for r in pq.roles[:2]:
        out.append(f"Role: {r}. Skills required: " + ", ".join(pq.skills or pq.categories or ["requirements"]))
    return list(dict.fromkeys(q for q in out if q.strip()))
