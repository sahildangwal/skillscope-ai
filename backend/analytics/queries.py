"""Analytical queries behind the API and dashboard.

All numbers are computed in PostgreSQL with parameterised SQL. A skill counts
once per posting. Shares are always "postings mentioning the skill / postings
in the selected set", so different months, roles and sources are comparable
whatever their size.

Postings are aggregated per distinct document first (``dc`` CTE: document ->
number of matching postings), then joined to the document's skills. This is
exact, because every posting of a document has the same skills, and fast,
because it joins 10^2–10^5 documents instead of 10^6 postings.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.stats import norm
from sqlalchemy import text

from backend.database.connection import get_engine


class UnknownSource(ValueError):
    pass


@dataclass(frozen=True)
class Filters:
    source: str
    role: str | None = None
    it_only: bool = False  # original project's 32-title IT subset (Kaggle source only)
    date_from: dt.date | None = None
    date_to: dt.date | None = None
    country: str | None = None
    # Denominator = postings listing at least one recognised skill. Use for sources
    # whose provider sometimes omits skills (data_jobs), so that changes in how
    # often skills are listed do not masquerade as changes in demand.
    skills_listed_only: bool = False

    def where(self) -> tuple[str, dict[str, Any]]:
        clauses = ["p.source_id = :source_id"]
        params: dict[str, Any] = {"source_id": source_id(self.source)}
        if self.role:
            clauses.append("p.role_id = (SELECT id FROM job_roles WHERE name = :role)")
            params["role"] = self.role
        if self.it_only:
            clauses.append("p.is_it_original")
        if self.date_from:
            clauses.append("p.posted_date >= :date_from")
            params["date_from"] = self.date_from
        if self.date_to:
            clauses.append("p.posted_date <= :date_to")
            params["date_to"] = self.date_to
        if self.country:
            clauses.append("p.country = :country")
            params["country"] = self.country
        if self.skills_listed_only:
            clauses.append("EXISTS (SELECT 1 FROM document_skill_set x WHERE x.document_id = p.document_id)")
        return " AND ".join(clauses), params

    @property
    def is_simple(self) -> bool:
        """Source, role and denominator only: precomputed monthly stats can be used."""
        return not (self.it_only or self.date_from or self.date_to or self.country)


def _plain(v: Any) -> Any:
    if isinstance(v, Decimal):
        return int(v) if v == v.to_integral_value() else float(v)
    return v


def _rows(sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    with get_engine().connect() as conn:
        return [{k: _plain(v) for k, v in r._mapping.items()} for r in conn.execute(text(sql), params)]


@lru_cache(maxsize=32)
def source_id(key: str) -> int:
    rows = _rows("SELECT id FROM data_sources WHERE key = :k", {"k": key})
    if not rows:
        raise UnknownSource(f"unknown source {key!r}")
    return rows[0]["id"]


_DC = """
    dc AS (SELECT p.document_id, count(*) AS n FROM job_postings p WHERE {where} GROUP BY p.document_id),
    ds AS NOT MATERIALIZED (SELECT document_id, skill_id FROM document_skill_set)
"""


# ---------------------------------------------------------------------------- sources & overview


def list_sources() -> list[dict[str, Any]]:
    return _rows(
        """SELECT s.key, s.name, s.description, s.url, s.is_synthetic,
                  count(p.id) AS postings, min(p.posted_date) AS date_min, max(p.posted_date) AS date_max,
                  count(DISTINCT p.role_id) AS roles, bool_or(p.is_it_original) AS has_it_subset
           FROM data_sources s LEFT JOIN job_postings p ON p.source_id = s.id
           GROUP BY s.id ORDER BY s.id""", {})


def overview(f: Filters) -> dict[str, Any]:
    where, params = f.where()
    head = _rows(
        f"""SELECT count(*) AS postings, count(DISTINCT p.document_id) AS distinct_texts,
                   count(DISTINCT p.role_id) AS roles, count(DISTINCT p.company) AS companies,
                   count(DISTINCT p.country) AS countries,
                   min(p.posted_date) AS date_min, max(p.posted_date) AS date_max
            FROM job_postings p WHERE {where}""", params)[0]
    skill_stats = _rows(
        f"""WITH {_DC.format(where=where)}
            SELECT (SELECT count(DISTINCT ds.skill_id) FROM dc JOIN ds USING (document_id)) AS distinct_skills,
                   (SELECT coalesce(sum(dc.n), 0) FROM dc
                    WHERE EXISTS (SELECT 1 FROM ds WHERE ds.document_id = dc.document_id))
                     AS postings_with_skills""", params)[0]
    return {**head, **skill_stats,
            "share_with_skills": (skill_stats["postings_with_skills"] / head["postings"]) if head["postings"] else 0.0}


def top_skills(f: Filters, limit: int = 20, category: str | None = None) -> dict[str, Any]:
    where, params = f.where()
    params |= {"limit": limit, "category": category}
    rows = _rows(
        f"""WITH {_DC.format(where=where)}
            SELECT s.canonical_name AS skill, c.name AS category, sum(dc.n)::bigint AS postings
            FROM dc JOIN ds USING (document_id) JOIN skills s ON s.id = ds.skill_id
            LEFT JOIN skill_categories c ON c.id = s.category_id
            WHERE (CAST(:category AS text) IS NULL OR c.name = :category)
            GROUP BY s.canonical_name, c.name ORDER BY postings DESC, skill LIMIT :limit""", params)
    total = _total(where, params)
    for r in rows:
        r["share"] = r["postings"] / total if total else 0.0
    return {"total_postings": total, "skills": rows}


def _total(where: str, params: dict[str, Any]) -> int:
    return _rows(f"SELECT count(*) AS n FROM job_postings p WHERE {where}", params)[0]["n"]


def category_breakdown(f: Filters) -> dict[str, Any]:
    """Share of postings mentioning at least one skill of each category."""
    where, params = f.where()
    rows = _rows(
        f"""WITH {_DC.format(where=where)},
            seen AS (SELECT DISTINCT ds.skill_id FROM dc JOIN ds USING (document_id)),
            dcat AS (SELECT DISTINCT ds.document_id, s.category_id FROM dc JOIN ds USING (document_id)
                     JOIN skills s ON s.id = ds.skill_id)
            SELECT c.name AS category, sum(dc.n) AS postings,
                   (SELECT count(*) FROM skills s2 WHERE s2.category_id = c.id
                      AND s2.id IN (SELECT skill_id FROM seen)) AS skills_seen
            FROM dc JOIN dcat USING (document_id) JOIN skill_categories c ON c.id = dcat.category_id
            GROUP BY c.id, c.name ORDER BY postings DESC""", params)
    total = _total(where, params)
    for r in rows:
        r["share"] = r["postings"] / total if total else 0.0
    return {"total_postings": total, "categories": rows}


def data_quality(source: str) -> dict[str, Any]:
    run = _rows(
        """SELECT r.file_name, r.finished_at, r.rows_read, r.rows_inserted, r.rows_duplicate,
                  r.rows_rejected, r.stats
           FROM ingestion_runs r WHERE r.source_id = :s AND r.status = 'completed'
           ORDER BY r.id DESC LIMIT 1""", {"s": source_id(source)})
    return run[0] if run else {}


def countries(source: str, limit: int = 200) -> list[str]:
    return [r["country"] for r in _rows(
        """SELECT country, count(*) FROM job_postings WHERE source_id = :s AND country IS NOT NULL
           GROUP BY 1 ORDER BY 2 DESC LIMIT :l""", {"s": source_id(source), "l": limit})]


def roles(f: Filters) -> list[dict[str, Any]]:
    where, params = f.where()
    return _rows(
        f"""SELECT r.name AS role, count(*) AS postings FROM job_postings p
            JOIN job_roles r ON r.id = p.role_id WHERE {where}
            GROUP BY r.name ORDER BY postings DESC""", params)


# ---------------------------------------------------------------------------- trends


def monthly_counts(f: Filters, skills: list[str] | None = None) -> dict[str, Any]:
    """Per month: total postings and postings mentioning each skill."""
    if f.is_simple:
        params = {"s": source_id(f.source), "role": f.role, "skills": skills}
        role_clause = ("m.role_id = (SELECT id FROM job_roles WHERE name = :role)" if f.role
                       else "m.role_id IS NULL")
        rows = _rows(
            f"""SELECT m.month, s.canonical_name AS skill, m.posting_count AS postings
                FROM monthly_skill_stats m JOIN skills s ON s.id = m.skill_id
                WHERE m.source_id = :s AND {role_clause}
                  AND (CAST(:skills AS text[]) IS NULL OR s.canonical_name = ANY(:skills))
                ORDER BY m.month""", params)
        col = "total_postings_with_skills" if f.skills_listed_only else "total_postings"
        totals = {r["month"]: r["n"] for r in _rows(
            f"""SELECT DISTINCT m.month, m.{col} AS n FROM monthly_skill_stats m
                WHERE m.source_id = :s AND {role_clause}""", params)}
    else:
        where, params = f.where()
        params["skills"] = skills
        rows = _rows(
            f"""WITH pm AS (SELECT date_trunc('month', p.posted_date)::date AS month, p.document_id, count(*) AS n
                            FROM job_postings p WHERE {where} AND p.posted_date IS NOT NULL GROUP BY 1, 2),
                     ds AS NOT MATERIALIZED (SELECT document_id, skill_id FROM document_skill_set)
                SELECT pm.month, s.canonical_name AS skill, sum(pm.n) AS postings
                FROM pm JOIN ds USING (document_id) JOIN skills s ON s.id = ds.skill_id
                WHERE CAST(:skills AS text[]) IS NULL OR s.canonical_name = ANY(:skills)
                GROUP BY pm.month, s.canonical_name ORDER BY pm.month""", params)
        totals = _monthly_totals(f)
    for r in rows:
        r["total"] = totals.get(r["month"], 0)
        r["share"] = r["postings"] / r["total"] if r["total"] else 0.0
    return {"months": [{"month": m, "total": n} for m, n in sorted(totals.items())], "series": rows}


def _monthly_totals(f: Filters) -> dict[dt.date, int]:
    where, params = f.where()
    return {r["month"]: r["n"] for r in _rows(
        f"""SELECT date_trunc('month', p.posted_date)::date AS month, count(*) AS n
            FROM job_postings p WHERE {where} AND p.posted_date IS NOT NULL GROUP BY 1""", params)}


def cochran_armitage(x: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """Cochran–Armitage test for a linear trend in proportions x/n over ordered
    periods (scores 0..T-1). Returns (z, two-sided p)."""
    t = np.arange(len(n), dtype=float)
    big_n = n.sum()
    if big_n == 0:
        return 0.0, 1.0
    p = x.sum() / big_n
    stat = np.sum(t * (x - n * p))
    var = p * (1 - p) * (np.sum(n * t * t) - np.sum(n * t) ** 2 / big_n)
    if var <= 0:
        return 0.0, 1.0
    z = stat / math.sqrt(var)
    return float(z), float(2 * norm.sf(abs(z)))


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    if m == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


TREND_ALPHA = 0.01
MIN_RELATIVE_CHANGE = 0.10
MIN_POSTINGS = 200


def trend_tests(f: Filters, min_postings: int = MIN_POSTINGS) -> dict[str, Any]:
    """Classify every skill as emerging / declining / stable, or not enough data.

    * Test: Cochran–Armitage trend test on monthly counts, Benjamini–Hochberg
      correction across skills (q < 0.01).
    * Effect size: weighted least-squares line through monthly shares; relative
      change = fitted last month / fitted first month − 1. It must be ≥ 10% in
      magnitude. With hundreds of thousands of postings, tiny changes are
      statistically significant without mattering.
    """
    data = monthly_counts(f)
    months = [m["month"] for m in data["months"]]
    totals = np.array([m["total"] for m in data["months"]], dtype=float)
    idx = {m: i for i, m in enumerate(months)}
    by_skill: dict[str, np.ndarray] = {}
    for r in data["series"]:
        by_skill.setdefault(r["skill"], np.zeros(len(months)))[idx[r["month"]]] = r["postings"]
    results = []
    t = np.arange(len(months), dtype=float)
    for skill, x in by_skill.items():
        if x.sum() < min_postings or len(months) < 3:
            results.append({"skill": skill, "postings": int(x.sum()), "status": "insufficient data"})
            continue
        z, p = cochran_armitage(x, totals)
        share = x / np.where(totals > 0, totals, 1)
        slope, intercept = np.polyfit(t, share, 1, w=np.sqrt(totals))
        start, end = intercept, intercept + slope * t[-1]
        rel = (end - start) / start if start > 0 else float("inf")
        results.append({"skill": skill, "postings": int(x.sum()), "mean_share": float(x.sum() / totals.sum()),
                        "share_start_fitted": float(start), "share_end_fitted": float(end),
                        "relative_change": float(rel), "z": z, "p_value": p})
    tested = [r for r in results if "p_value" in r]
    q = benjamini_hochberg(np.array([r["p_value"] for r in tested]))
    for r, qv in zip(tested, q):
        r["q_value"] = float(qv)
        if qv < TREND_ALPHA and r["relative_change"] >= MIN_RELATIVE_CHANGE:
            r["status"] = "emerging"
        elif qv < TREND_ALPHA and r["relative_change"] <= -MIN_RELATIVE_CHANGE:
            r["status"] = "declining"
        else:
            r["status"] = "stable"
    results.sort(key=lambda r: -r["postings"])
    return {
        "months": len(months), "period": [months[0], months[-1]] if months else None,
        "method": {"test": "Cochran–Armitage trend test on monthly proportions",
                   "correction": "Benjamini–Hochberg", "alpha": TREND_ALPHA,
                   "min_relative_change": MIN_RELATIVE_CHANGE, "min_postings": min_postings},
        "skills": results,
    }


# ---------------------------------------------------------------------------- roles


def skill_combinations(f: Filters, limit: int = 20, min_postings: int = 20) -> dict[str, Any]:
    """Most frequent skill pairs within the filtered postings, with lift
    (observed co-occurrence / co-occurrence expected if independent)."""
    where, params = f.where()
    params |= {"limit": limit, "min": min_postings}
    rows = _rows(
        f"""WITH {_DC.format(where=where)},
            single AS (SELECT ds.skill_id, sum(dc.n) AS n FROM dc JOIN ds USING (document_id) GROUP BY 1),
            pairs AS (SELECT a.skill_id AS a, b.skill_id AS b, sum(dc.n) AS n
                      FROM dc JOIN ds a USING (document_id)
                      JOIN ds b ON b.document_id = a.document_id AND a.skill_id < b.skill_id
                      GROUP BY 1, 2 HAVING sum(dc.n) >= :min)
            SELECT sa.canonical_name AS skill_a, sb.canonical_name AS skill_b, pairs.n AS postings,
                   pairs.n::float * (SELECT sum(n) FROM dc) / (s1.n * s2.n) AS lift
            FROM pairs JOIN single s1 ON s1.skill_id = pairs.a JOIN single s2 ON s2.skill_id = pairs.b
            JOIN skills sa ON sa.id = pairs.a JOIN skills sb ON sb.id = pairs.b
            ORDER BY pairs.n DESC LIMIT :limit""", params)
    total = _total(where, params)
    for r in rows:
        r["share"] = r["postings"] / total if total else 0.0
    return {"total_postings": total, "pairs": rows}


def associated_skills(f: Filters, skill: str, limit: int = 15) -> dict[str, Any]:
    """Skills that appear alongside ``skill``: P(other | skill) and lift."""
    where, params = f.where()
    params |= {"skill": skill, "limit": limit}
    rows = _rows(
        f"""WITH {_DC.format(where=where)},
            target AS (SELECT ds.document_id FROM ds JOIN skills s ON s.id = ds.skill_id
                       WHERE s.canonical_name = :skill),
            base AS (SELECT sum(dc.n) AS n FROM dc WHERE document_id IN (SELECT document_id FROM target)),
            other AS (SELECT ds.skill_id, sum(dc.n) AS n FROM dc JOIN ds USING (document_id) GROUP BY 1)
            SELECT s.canonical_name AS skill, sum(dc.n) AS postings,
                   sum(dc.n)::float / (SELECT n FROM base) AS conditional_share,
                   (sum(dc.n)::float / (SELECT n FROM base)) / (o.n::float / (SELECT sum(n) FROM dc)) AS lift
            FROM dc JOIN ds USING (document_id) JOIN skills s ON s.id = ds.skill_id
            JOIN other o ON o.skill_id = ds.skill_id
            WHERE dc.document_id IN (SELECT document_id FROM target) AND s.canonical_name <> :skill
            GROUP BY s.canonical_name, o.n ORDER BY postings DESC LIMIT :limit""", params)
    base = _rows(f"""WITH {_DC.format(where=where)}
                     SELECT coalesce(sum(dc.n), 0) AS n FROM dc JOIN ds USING (document_id)
                     JOIN skills s ON s.id = ds.skill_id WHERE s.canonical_name = :skill""", params)[0]["n"]
    return {"skill": skill, "postings_with_skill": base, "associated": rows}


def compare_roles(source: str, role_names: list[str], limit: int = 15, **kw) -> dict[str, Any]:
    """Union of each role's top ``limit`` skills, with every role's actual share
    for every skill in the union (0.0 only if the role never asks for it)."""
    out = {r: top_skills(Filters(source=source, role=r, **kw), limit=1000) for r in role_names}
    union: list[str] = []
    for r in role_names:
        for s in out[r]["skills"][:limit]:
            if s["skill"] not in union:
                union.append(s["skill"])
    shares = {r: {s["skill"]: s["share"] for s in out[r]["skills"]} for r in role_names}
    table = [{"skill": skill, **{r: shares[r].get(skill, 0.0) for r in role_names}} for skill in union]
    return {"roles": {r: out[r]["total_postings"] for r in role_names}, "skills": table}


# ---------------------------------------------------------------------------- evidence


def postings(f: Filters, skill: str | None = None, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    where, params = f.where()
    params |= {"skill": skill, "limit": limit, "offset": offset}
    skill_clause = ("AND p.document_id IN (SELECT ds.document_id FROM document_skills ds JOIN skills s "
                    "ON s.id = ds.skill_id WHERE s.canonical_name = :skill)") if skill else ""
    rows = _rows(
        f"""SELECT p.id, p.source_record_id, p.job_title, r.name AS role, p.company, p.country,
                   p.location, p.posted_date, p.work_type, p.document_id,
                   (SELECT string_agg(DISTINCT s.canonical_name, ', ' ORDER BY s.canonical_name)
                    FROM document_skills ds JOIN skills s ON s.id = ds.skill_id
                    WHERE ds.document_id = p.document_id) AS skills
            FROM job_postings p LEFT JOIN job_roles r ON r.id = p.role_id
            WHERE {where} {skill_clause}
            ORDER BY p.posted_date DESC NULLS LAST, p.id LIMIT :limit OFFSET :offset""", params)
    return {"postings": rows}


def document_evidence(document_id: int) -> dict[str, Any]:
    doc = _rows("""SELECT id, skills_format, description_raw, skills_raw, responsibilities_raw
                   FROM job_documents WHERE id = :d""", {"d": document_id})
    skills = _rows("""SELECT s.canonical_name AS skill, ds.method, ds.confidence, ds.field, ds.evidence
                      FROM document_skills ds JOIN skills s ON s.id = ds.skill_id
                      WHERE ds.document_id = :d ORDER BY s.canonical_name, ds.method""", {"d": document_id})
    return {"document": doc[0] if doc else None, "skills": skills}


def skills_by_role(f: Filters, skills: list[str], min_role_postings: int = 200) -> list[dict[str, Any]]:
    """Share of each role's postings that name each of ``skills`` (one query).
    Roles with fewer than ``min_role_postings`` postings in scope are left out."""
    where, params = f.where()
    params |= {"skills": skills, "min": min_role_postings}
    return _rows(
        f"""WITH rc AS (SELECT p.role_id, p.document_id, count(*) AS n FROM job_postings p
                        WHERE {where} AND p.role_id IS NOT NULL GROUP BY 1, 2),
                 totals AS (SELECT role_id, sum(n) AS total FROM rc GROUP BY 1 HAVING sum(n) >= :min)
            SELECT r.name AS role, s.canonical_name AS skill, coalesce(sum(rc.n), 0) AS postings, t.total
            FROM totals t JOIN job_roles r ON r.id = t.role_id
            CROSS JOIN skills s
            LEFT JOIN (rc JOIN document_skill_set ds ON ds.document_id = rc.document_id)
                   ON rc.role_id = t.role_id AND ds.skill_id = s.id
            WHERE s.canonical_name = ANY(:skills)
            GROUP BY r.name, s.canonical_name, t.total ORDER BY r.name, s.canonical_name""", params)
