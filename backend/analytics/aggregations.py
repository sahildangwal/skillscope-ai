"""Pre-computed aggregates, rebuilt per source with set-based SQL.

* ``monthly_skill_stats``: for each month (and each role), the number of postings
  mentioning each skill, stored together with the month's total number of
  postings. Shares are therefore always computed against the right
  denominator. This fixes the original analysis, which compared raw totals
  across partial years.
* ``skill_cooccurrences``: for each pair of skills, the number of postings (and
  distinct texts) mentioning both.

A skill counts once per posting, whatever method found it.
"""

from __future__ import annotations

import logging
import time

import psycopg

from backend.database.connection import psycopg_dsn

logger = logging.getLogger(__name__)

_DOC_SKILLS = "SELECT DISTINCT document_id, skill_id FROM document_skills"


def compute_monthly_stats(conn: psycopg.Connection, source_id: int) -> int:
    conn.execute("DELETE FROM monthly_skill_stats WHERE source_id = %s", (source_id,))
    params = {"s": source_id}
    base = """
        WITH p AS (
            SELECT document_id, role_id, date_trunc('month', posted_date)::date AS month
            FROM job_postings WHERE source_id = %(s)s AND posted_date IS NOT NULL
        ), ds AS ({ds})
    """.format(ds=_DOC_SKILLS)
    # All roles (role_id NULL)
    conn.execute(base + """
        , totals AS (SELECT month, count(*) AS n FROM p GROUP BY month)
        INSERT INTO monthly_skill_stats (source_id, month, skill_id, role_id, posting_count, total_postings)
        SELECT %(s)s, p.month, ds.skill_id, NULL, count(*), t.n
        FROM p JOIN ds USING (document_id) JOIN totals t USING (month)
        GROUP BY p.month, ds.skill_id, t.n""", params)
    # Per role
    conn.execute(base + """
        , totals AS (SELECT month, role_id, count(*) AS n FROM p WHERE role_id IS NOT NULL GROUP BY month, role_id)
        INSERT INTO monthly_skill_stats (source_id, month, skill_id, role_id, posting_count, total_postings)
        SELECT %(s)s, p.month, ds.skill_id, p.role_id, count(*), t.n
        FROM p JOIN ds USING (document_id) JOIN totals t USING (month, role_id)
        GROUP BY p.month, ds.skill_id, p.role_id, t.n""", params)
    return conn.execute("SELECT count(*) FROM monthly_skill_stats WHERE source_id = %s",
                        (source_id,)).fetchone()[0]


def compute_cooccurrences(conn: psycopg.Connection, source_id: int) -> int:
    conn.execute("DELETE FROM skill_cooccurrences WHERE source_id = %s", (source_id,))
    conn.execute(f"""
        WITH dc AS (
            SELECT document_id, count(*) AS n FROM job_postings WHERE source_id = %(s)s GROUP BY document_id
        ), ds AS ({_DOC_SKILLS})
        INSERT INTO skill_cooccurrences (source_id, skill_a_id, skill_b_id, posting_count, document_count)
        SELECT %(s)s, a.skill_id, b.skill_id, sum(dc.n), count(*)
        FROM dc
        JOIN ds a ON a.document_id = dc.document_id
        JOIN ds b ON b.document_id = dc.document_id AND a.skill_id < b.skill_id
        GROUP BY a.skill_id, b.skill_id""", {"s": source_id})
    return conn.execute("SELECT count(*) FROM skill_cooccurrences WHERE source_id = %s",
                        (source_id,)).fetchone()[0]


def compute_all() -> dict:
    out = {}
    with psycopg.connect(psycopg_dsn()) as conn:
        conn.execute("SET work_mem = '256MB'")
        for source_id, key in conn.execute("SELECT id, key FROM data_sources ORDER BY id").fetchall():
            t0 = time.monotonic()
            monthly = compute_monthly_stats(conn, source_id)
            pairs = compute_cooccurrences(conn, source_id)
            conn.commit()
            out[key] = {"monthly_rows": monthly, "cooccurrence_pairs": pairs,
                        "seconds": round(time.monotonic() - t0, 1)}
            logger.info("Aggregates for %s: %s", key, out[key])
    return out
