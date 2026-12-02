"""Citation and number verification for generated answers.

* Citations: every [F#] / [P#] marker must name a fact or passage that was
  actually given to the model.
* Numbers: every number in the answer must match a fact (within rounding), or
  appear in the question or a cited passage, or be a small count or a year.
  Anything else is an unverified number, and the answer is rejected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.rag.analysis import Fact

CITE = re.compile(r"\[([FP]\d+)\]")
NUMBER = re.compile(r"(?<![\w.#])([-+−]?\d[\d,]*(?:\.\d+)?)\s*(%?)")


@dataclass
class Verification:
    cited: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    unverified_numbers: list[str] = field(default_factory=list)
    uncited: bool = False  # facts were available but the answer cites none of them

    @property
    def ok(self) -> bool:
        return not self.invalid_citations and not self.unverified_numbers and not self.uncited


def _allowed_values(facts: list[Fact], extra_texts: list[str]) -> tuple[list[float], set[float]]:
    """(percentages, plain numbers) that may appear in the answer."""
    pcts: list[float] = []
    plain: set[float] = set()
    for f in facts:
        for m in NUMBER.finditer(f.text):
            v = _num(m.group(1))
            if v is None:
                continue
            (pcts.append(v) if m.group(2) == "%" else plain.add(v))
        if f.unit == "share" and isinstance(f.value, float):
            pcts.append(f.value * 100)
        if f.unit == "change" and isinstance(f.value, float):
            pcts.append(f.value * 100)
    for t in extra_texts:
        for m in NUMBER.finditer(t):
            v = _num(m.group(1))
            if v is not None:
                (pcts.append(v) if m.group(2) == "%" else plain.add(v))
    return pcts, plain


def _num(s: str) -> float | None:
    try:
        return float(s.replace(",", "").replace("−", "-"))
    except ValueError:
        return None


def verify(answer: str, facts: list[Fact], passage_ids: list[str], question: str,
           passage_texts: dict[str, str], own_texts: list[str] | None = None) -> Verification:
    """``own_texts``: notes and limitations SkillScope itself showed the model; their
    numbers (e.g. "declines of 10-15%") may be repeated."""
    v = Verification()
    from backend.rag.llm import clean

    answer = clean(answer)
    known = {f.id for f in facts} | set(passage_ids)
    for c in CITE.findall(answer):
        (v.cited if c in known else v.invalid_citations).append(c)
    cited_text = [passage_texts[c] for c in v.cited if c in passage_texts]
    pcts, plain = _allowed_values(facts, [question, *cited_text, *(own_texts or [])])
    v.uncited = bool(facts) and not any(c.startswith("F") for c in v.cited)
    body = CITE.sub(" ", answer)  # citation markers are not numbers
    for m in NUMBER.finditer(body):
        raw, is_pct = m.group(1), m.group(2) == "%"
        val = _num(raw)
        if val is None:
            continue
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        tol = 0.05 if decimals >= 1 else 0.5
        if is_pct:
            if any(abs(abs(val) - abs(p)) <= tol + 1e-9 for p in pcts):
                continue
            # "10-15%": a range whose lower end carries no % sign of its own.
            if any(abs(abs(val) - p) <= tol + 1e-9 for p in plain):
                continue
        else:
            if val in plain or (val.is_integer() and (0 <= val <= 12 or 1990 <= val <= 2035)):
                continue
            if any(abs(val - p) <= tol + 1e-9 for p in plain):
                continue
            # A share written without the % sign ("0.58") or a ratio such as lift.
            if any(abs(val - p) <= 0.005 for p in plain):
                continue
        v.unverified_numbers.append(raw + ("%" if is_pct else ""))
    v.cited = list(dict.fromkeys(v.cited))
    return v
