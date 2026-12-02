"""Time series of skill demand, built with SQL.

Value = share of postings (in %) that name the skill, per period, with postings
that list at least one skill as the denominator (real data) or the original IT
subset (synthetic data). Shares, not counts, so periods with more postings
do not look like growth.

* real (2023 only): weekly (Monday-start) series. Weeks not fully inside the
  data range are dropped (2023-01-01 is a Sunday, so the first week is partial).
* original_synthetic (Sep 2021 to Sep 2023): monthly series. The partial first
  and last months are kept because shares are still comparable.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd
from sqlalchemy import text

from backend.database.connection import get_engine

SOURCES = {"real": "lukebarousse_data_jobs", "original_synthetic": "kaggle_job_descriptions"}
FREQ = {"real": "week", "original_synthetic": "month"}


@dataclass
class Series:
    dataset: str
    skill: str
    role: str | None
    freq: str  # "week" | "month"
    frame: pd.DataFrame  # columns: period (date), postings, total, share (percent)

    @property
    def values(self):
        return self.frame["share"].to_numpy(dtype=float)

    @property
    def periods(self) -> list[dt.date]:
        return list(self.frame["period"])


class UnknownSkill(KeyError):
    pass


def get_series(dataset: str, skill: str, role: str | None = None) -> Series:
    src, freq = SOURCES[dataset], FREQ[dataset]
    where = ["s.key = :src", "p.posted_date IS NOT NULL"]
    params: dict = {"src": src, "skill": skill, "role": role}
    if dataset == "real":
        where.append("EXISTS (SELECT 1 FROM document_skill_set x WHERE x.document_id = p.document_id)")
    else:
        where.append("p.is_it_original")
    if role:
        where.append("p.role_id = (SELECT id FROM job_roles WHERE name = :role)")
    sql = f"""
        WITH p AS (
            SELECT date_trunc('{freq}', p.posted_date)::date AS period, p.document_id
            FROM job_postings p JOIN data_sources s ON s.id = p.source_id WHERE {' AND '.join(where)}),
        dc AS (SELECT period, document_id, count(*) AS n FROM p GROUP BY 1, 2),
        tot AS (SELECT period, sum(n) AS total FROM dc GROUP BY 1),
        hit AS (SELECT dc.period, sum(dc.n) AS postings FROM dc
                JOIN document_skill_set ds ON ds.document_id = dc.document_id
                JOIN skills k ON k.id = ds.skill_id AND k.canonical_name = :skill GROUP BY 1)
        SELECT tot.period, coalesce(hit.postings, 0) AS postings, tot.total,
               (SELECT min(posted_date) FROM job_postings jp JOIN data_sources s2 ON s2.id = jp.source_id
                 WHERE s2.key = :src) AS dmin,
               (SELECT max(posted_date) FROM job_postings jp JOIN data_sources s2 ON s2.id = jp.source_id
                 WHERE s2.key = :src) AS dmax
        FROM tot LEFT JOIN hit USING (period) ORDER BY tot.period"""
    with get_engine().connect() as conn:
        exists = conn.execute(text("SELECT 1 FROM skills WHERE canonical_name = :s"), {"s": skill}).scalar()
        if not exists:
            raise UnknownSkill(skill)
        rows = conn.execute(text(sql), params).all()
    df = pd.DataFrame(rows, columns=["period", "postings", "total", "dmin", "dmax"])
    if df.empty:
        return Series(dataset, skill, role, freq, pd.DataFrame(columns=["period", "postings", "total", "share"]))
    if freq == "week":  # keep complete weeks only
        dmin, dmax = df["dmin"].iloc[0], df["dmax"].iloc[0]
        df = df[(df["period"] >= dmin) & (df["period"] + dt.timedelta(days=6) <= dmax)]
    df = df.drop(columns=["dmin", "dmax"]).astype({"postings": int, "total": int})
    df["share"] = 100.0 * df["postings"] / df["total"]
    return Series(dataset, skill, role, freq, df.reset_index(drop=True))


def growth_summary(s: Series) -> dict:
    """Quarter-over-quarter (weekly real data) or year-over-year (monthly synthetic data) change in share,
    pooled over periods (postings / total), not averaged."""
    df = s.frame.copy()
    if df.empty:
        return {}
    key = df["period"].map(lambda d: f"{d.year}-Q{(d.month - 1) // 3 + 1}") if s.freq == "week" else \
        df["period"].map(lambda d: str(d.year))
    agg = df.groupby(key, sort=True)[["postings", "total"]].sum()
    agg["share"] = 100 * agg["postings"] / agg["total"]
    rows = [{"period": k, "share": float(v.share), "postings": int(v.postings), "total": int(v.total)}
            for k, v in agg.iterrows()]
    for prev, cur in zip(rows, rows[1:]):
        cur["change_pct_points"] = cur["share"] - prev["share"]
        cur["relative_change"] = (cur["share"] / prev["share"] - 1) if prev["share"] else None
    return {"granularity": "quarter" if s.freq == "week" else "year", "periods": rows}
