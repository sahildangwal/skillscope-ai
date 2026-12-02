"""Turn a parsed question into facts computed with SQL.

Every number the assistant may state is a ``Fact``: a sentence with the
formatted value, the raw value, and the exact analytical query (function and
parameters) that produced it, so it can be traced and re-run. The LLM never
computes numbers; it may only repeat these.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field
from typing import Any

from backend.analytics import queries as q
from backend.rag.query_processor import ORIGINAL, REAL, ParsedQuery

SOURCE_LABEL = {REAL: "real 2023 job postings (data_jobs)",
                ORIGINAL: "the original project's IT subset (synthetic Kaggle data)"}
MIN_RELIABLE_POSTINGS = 500


@dataclass
class Fact:
    id: str
    text: str
    value: float | int | None
    unit: str  # "share" | "count" | "ratio" | "change" | "none"
    query: dict[str, Any]


@dataclass
class Analysis:
    facts: list[Fact] = field(default_factory=list)
    chart: dict[str, Any] | None = None
    base_postings: int | None = None  # size of the population the main numbers describe
    limitations: list[str] = field(default_factory=list)
    method: str = ""
    found_data: bool = False

    def add(self, text: str, value: float | int | None, unit: str, query: dict[str, Any]) -> Fact:
        f = Fact(f"F{len(self.facts) + 1}", text, value, unit, query)
        self.facts.append(f)
        return f

    def to_dict(self) -> dict[str, Any]:
        return {"facts": [asdict(f) for f in self.facts], "chart": self.chart, "base_postings": self.base_postings,
                "limitations": self.limitations, "method": self.method}


def pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _filters(pq: ParsedQuery, role: str | None = None) -> q.Filters:
    if pq.source == REAL:
        return q.Filters(source=REAL, role=role, skills_listed_only=True)
    return q.Filters(source=ORIGINAL, role=role, it_only=True)


def _qdesc(fn: str, f: q.Filters, **extra: Any) -> dict[str, Any]:
    params = {k: (v.isoformat() if isinstance(v, dt.date) else v) for k, v in f.__dict__.items()
              if v not in (None, False)}
    return {"function": f"backend.analytics.queries.{fn}", "params": {**params, **extra}}


def _scope(pq: ParsedQuery, role: str | None) -> str:
    who = f"{role} postings" if role else "postings"
    return f"{who} in {SOURCE_LABEL[pq.source]}"


def run(pq: ParsedQuery) -> Analysis:
    a = Analysis()
    if pq.role_unresolved:
        a.limitations.append("The question is about a role that is not in the data, so no statistics were computed.")
        return a
    role = pq.roles[0] if pq.roles else None
    handler = {
        "top_skills": _top_skills, "skill_demand": _skill_demand, "compare_skills": _compare_skills,
        "associated": _associated, "skill_trend": _skill_trend, "trend_overview": _trend_overview,
        "compare_roles": _compare_roles,
    }[pq.intent]
    handler(pq, role, a)
    if pq.source == REAL:
        a.method += (" Shares use postings that list at least one skill as the denominator: the data provider "
                     "omits skill lists for some postings, and more often late in 2023.")
    else:
        a.limitations.append("This dataset is synthetic: every role has one fixed text, so it reproduces the "
                             "original project's analysis but does not describe the real job market.")
    if a.base_postings is not None and a.base_postings < MIN_RELIABLE_POSTINGS:
        a.limitations.append(f"Only {a.base_postings:,} postings are in scope, so these shares are imprecise.")
    return a


# ---------------------------------------------------------------------------- handlers


def _top_skills(pq: ParsedQuery, role: str | None, a: Analysis) -> None:
    f = _filters(pq, role)
    cat = pq.categories[0] if pq.categories else None
    res = q.top_skills(f, limit=10, category=cat)
    a.base_postings = res["total_postings"]
    qd = _qdesc("top_skills", f, limit=10, category=cat)
    what = f"{cat.lower()}" if cat else "skills"
    a.method = (f"Share of {_scope(pq, role)} that name each {what[:-1] if what.endswith('s') else what}, "
                "counting a skill once per posting.")
    if not res["skills"]:
        a.limitations.append(f"No {what} were found in {_scope(pq, role)}.")
        return
    a.found_data = True
    a.add(f"{res['total_postings']:,} {_scope(pq, role)} are in scope.", res["total_postings"], "count", qd)
    for i, s in enumerate(res["skills"], 1):
        a.add(f"#{i} {s['skill']}: named in {pct(s['share'])} of {role or 'all'} postings "
              f"({s['postings']:,} postings).", s["share"], "share", qd)
    a.chart = {"type": "bar", "title": f"Most requested {what}" + (f" · {role}" if role else ""),
               "rows": [{"label": s["skill"], "value": s["share"]} for s in res["skills"]]}


def _skill_demand(pq: ParsedQuery, role: str | None, a: Analysis) -> None:
    skill = pq.skills[0]
    f = _filters(pq, role)
    res = q.top_skills(f, limit=1000)
    qd = _qdesc("top_skills", f, limit=1000)
    a.base_postings = res["total_postings"]
    a.method = f"Share of {_scope(pq, role)} that name {skill}, and its rank among all skills."
    ranked = res["skills"]
    hit = next(((i, s) for i, s in enumerate(ranked, 1) if s["skill"] == skill), None)
    if hit is None:
        a.limitations.append(f"{skill} does not appear in any {_scope(pq, role)}.")
        a.add(f"{skill} appears in 0 of {res['total_postings']:,} {_scope(pq, role)}.", 0, "count", qd)
        return
    a.found_data = True
    rank, s = hit
    a.add(f"{skill} is named in {pct(s['share'])} of {_scope(pq, role)} ({s['postings']:,} of "
          f"{res['total_postings']:,}).", s["share"], "share", qd)
    a.add(f"{skill} ranks #{rank} of {len(ranked)} skills by share.", rank, "count", qd)
    if not role:
        by_role = q.skills_by_role(f, [skill])
        by_role = sorted(by_role, key=lambda r: -(r["postings"] / r["total"]))[:6]
        qd2 = _qdesc("skills_by_role", f, skills=[skill])
        for r in by_role:
            a.add(f"{r['role']}: {skill} is named in {pct(r['postings'] / r['total'])} of postings.",
                  r["postings"] / r["total"], "share", qd2)
        a.chart = {"type": "bar", "title": f"Share of postings naming {skill}, by role",
                   "rows": [{"label": r["role"], "value": r["postings"] / r["total"]} for r in by_role]}


def _compare_skills(pq: ParsedQuery, role: str | None, a: Analysis) -> None:
    skills = pq.skills[:4]
    f = _filters(pq, role)
    if role:
        res = q.top_skills(f, limit=1000)
        a.base_postings = res["total_postings"]
        qd = _qdesc("top_skills", f, limit=1000)
        shares = {s["skill"]: s for s in res["skills"]}
        a.method = f"Share of {_scope(pq, role)} that name each skill."
        for sk in skills:
            s = shares.get(sk)
            a.add(f"{sk} is named in {pct(s['share']) if s else '0.0%'} of {role} postings.",
                  s["share"] if s else 0.0, "share", qd)
        a.found_data = bool(shares)
        a.chart = {"type": "bar", "title": f"Share of {role} postings",
                   "rows": [{"label": sk, "value": shares[sk]["share"] if sk in shares else 0.0} for sk in skills]}
        return
    rows = q.skills_by_role(f, skills)
    qd = _qdesc("skills_by_role", f, skills=skills)
    a.method = (f"For each role with at least 200 postings in {SOURCE_LABEL[pq.source]}, the share of the role's "
                "postings that name each skill.")
    if not rows:
        a.limitations.append("No roles had enough postings to compare.")
        return
    a.found_data = True
    by_role: dict[str, dict[str, float]] = {}
    for r in rows:
        by_role.setdefault(r["role"], {})[r["skill"]] = r["postings"] / r["total"]
    lead = skills[0]
    for role_name, shares in sorted(by_role.items(), key=lambda kv: -kv[1].get(lead, 0)):
        parts = "; ".join(f"{sk} {pct(shares.get(sk, 0.0))}" for sk in skills)
        a.add(f"{role_name}: {parts}.", None, "none", qd)
        for sk in skills:
            a.facts[-1].query = qd  # same query for every row
    a.chart = {"type": "grouped_bar", "title": "Share of postings naming each skill, by role", "series": skills,
               "rows": [{"label": r, **{sk: by_role[r].get(sk, 0.0) for sk in skills}}
                        for r in sorted(by_role, key=lambda r: -by_role[r].get(lead, 0))]}


def _associated(pq: ParsedQuery, role: str | None, a: Analysis) -> None:
    skill = pq.skills[0]
    f = _filters(pq, role)
    res = q.associated_skills(f, skill, limit=10)
    qd = _qdesc("associated_skills", f, skill=skill, limit=10)
    a.base_postings = res["postings_with_skill"]
    a.method = (f"Among {_scope(pq, role)} that name {skill}: the share that also name each other skill, and the "
                "lift (how much more often the pair appears than if the two skills were independent).")
    if not res["associated"]:
        a.limitations.append(f"No postings in scope name {skill}.")
        return
    a.found_data = True
    a.add(f"{res['postings_with_skill']:,} {_scope(pq, role)} name {skill}.", res["postings_with_skill"], "count", qd)
    for s in res["associated"]:
        a.add(f"{s['skill']} appears in {pct(s['conditional_share'])} of postings that name {skill} "
              f"(lift {s['lift']:.2f}).", s["conditional_share"], "share", qd)
    a.chart = {"type": "bar", "title": f"Skills named alongside {skill}",
               "rows": [{"label": s["skill"], "value": s["conditional_share"]} for s in res["associated"]]}


def _trend_row(res: dict, skill: str) -> dict | None:
    return next((r for r in res["skills"] if r["skill"] == skill), None)


def _skill_trend(pq: ParsedQuery, role: str | None, a: Analysis) -> None:
    f = _filters(pq, role)
    skills = pq.skills[:4]
    tests = q.trend_tests(f)
    qd_t = _qdesc("trend_tests", f)
    monthly = q.monthly_counts(f, skills)
    qd_m = _qdesc("monthly_counts", f, skills=skills)
    period = " to ".join(str(p) for p in tests["period"] or [])
    a.method = (f"Monthly share of {_scope(pq, role)} naming the skill ({tests['months']} months, {period}); "
                "Cochran-Armitage trend test with Benjamini-Hochberg correction (q < 0.01) and a fitted change of "
                "at least 10% to call a skill emerging or declining.")
    series = [r for r in monthly["series"] if r["skill"] in skills]
    a.base_postings = sum(m["total"] for m in monthly["months"])
    for sk in skills:
        row = _trend_row(tests, sk)
        pts = sorted((r for r in series if r["skill"] == sk), key=lambda r: r["month"])
        if not row or not pts:
            a.limitations.append(f"{sk} has too few postings in scope to test for a trend.")
            continue
        a.found_data = True
        first, last = pts[0], pts[-1]
        a.add(f"{sk}: {pct(first['share'])} of postings in {first['month']:%b %Y} and {pct(last['share'])} in "
              f"{last['month']:%b %Y}.", last["share"], "share", qd_m)
        if "relative_change" in row:
            a.add(f"{sk}: fitted change over the period {row['relative_change'] * 100:+.1f}%, classified as "
                  f"{row['status']} (q = {row['q_value']:.2g}).", row["relative_change"], "change", qd_t)
        else:
            a.add(f"{sk}: classified as {row['status']}.", None, "none", qd_t)
    if series:
        a.chart = {"type": "line", "title": "Monthly share of postings", "series": skills,
                   "rows": [{"label": r["month"].isoformat(), "series": r["skill"], "value": r["share"]}
                            for r in series]}


def _trend_overview(pq: ParsedQuery, role: str | None, a: Analysis) -> None:
    f = _filters(pq, role)
    tests = q.trend_tests(f)
    qd = _qdesc("trend_tests", f)
    cat = pq.categories[0] if pq.categories else None
    from backend.nlp.skill_taxonomy import get_taxonomy

    tax = get_taxonomy()
    rows = [r for r in tests["skills"] if "relative_change" in r and (not cat or tax.category_of(r["skill"]) == cat)]
    period = " to ".join(str(p) for p in tests["period"] or [])
    a.method = (f"Every skill with at least 200 postings in {_scope(pq, role)} ({tests['months']} months, {period}) "
                "tested with Cochran-Armitage (Benjamini-Hochberg, q < 0.01); emerging or declining needs a fitted "
                "change of at least 10%.")
    a.base_postings = None
    tested = len(rows)
    up = sorted((r for r in rows if r["status"] == "emerging"), key=lambda r: -r["postings"])
    down = sorted((r for r in rows if r["status"] == "declining"), key=lambda r: -r["postings"])
    a.add(f"{tested} skills{f' in {cat}' if cat else ''} were tested: {len(up)} emerging, {len(down)} declining, "
          f"{tested - len(up) - len(down)} stable.", tested, "count", qd)
    if not tested:
        a.limitations.append("No skills had enough postings to test.")
        return
    a.found_data = True
    show_up = [] if pq.direction == "declining" else up[:6]
    show_down = [] if pq.direction == "emerging" else down[:6]
    for r in show_up + show_down:
        a.add(f"{r['skill']}: {r['status']}, fitted change {r['relative_change'] * 100:+.1f}% "
              f"({r['postings']:,} postings, average share {pct(r['mean_share'])}).", r["relative_change"], "change", qd)
    if cat and not (up or down):
        for r in sorted(rows, key=lambda r: -r["postings"])[:5]:
            a.add(f"{r['skill']}: stable, fitted change {r['relative_change'] * 100:+.1f}% "
                  f"(average share {pct(r['mean_share'])}).", r["relative_change"], "change", qd)
    chosen = show_up + show_down or sorted(rows, key=lambda r: -r["postings"])[:8]
    a.chart = {"type": "diverging", "title": "Fitted change in share over the period",
               "rows": [{"label": r["skill"], "value": r["relative_change"]} for r in chosen]}
    if pq.source == REAL:
        a.limitations.append("One year of data (2023). The provider also listed slightly fewer skills per posting "
                             "late in the year, so declines of 10-15% should be read with caution.")


def _compare_roles(pq: ParsedQuery, role: str | None, a: Analysis) -> None:
    roles = pq.roles[:3]
    kw = {"skills_listed_only": True} if pq.source == REAL else {"it_only": True}
    res = q.compare_roles(pq.source, roles, limit=8, **kw)
    qd = {"function": "backend.analytics.queries.compare_roles",
          "params": {"source": pq.source, "role_names": roles, "limit": 8, **kw}}
    a.method = "For each role, the share of its postings that name each skill (union of each role's top 8 skills)."
    a.base_postings = min(res["roles"].values()) if res["roles"] else None
    a.found_data = bool(res["skills"])
    for r, n in res["roles"].items():
        a.add(f"{n:,} {r} postings are in scope.", n, "count", qd)
    rows = sorted(res["skills"], key=lambda s: -abs(s[roles[0]] - s[roles[1]]))
    for s in rows:
        parts = "; ".join(f"{r} {pct(s[r])}" for r in roles)
        a.add(f"{s['skill']}: {parts}.", None, "none", qd)
    a.chart = {"type": "grouped_bar", "title": "Share of postings naming each skill", "series": roles,
               "rows": [{"label": s["skill"], **{r: s[r] for r in roles}} for s in res["skills"]]}
