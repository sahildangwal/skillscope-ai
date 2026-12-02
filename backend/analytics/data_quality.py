"""Data-quality and ingestion report, computed from the database.

    python -m backend.analytics.data_quality     # writes docs/data_quality.md

Every figure is a query result; the report records when it was generated.
"""

from __future__ import annotations

import datetime as dt
import json

import psycopg

from backend.config import PROJECT_ROOT
from backend.database.connection import psycopg_dsn

REPORT_PATH = PROJECT_ROOT / "docs" / "data_quality.md"


def collect() -> dict:
    out: dict = {"generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "sources": {}}
    with psycopg.connect(psycopg_dsn()) as conn:
        sources = conn.execute("SELECT id, key, name, is_synthetic FROM data_sources ORDER BY id").fetchall()
        for sid, key, name, synthetic in sources:
            run = conn.execute(
                """SELECT file_name, status, rows_read, rows_inserted, rows_duplicate, rows_rejected, stats
                   FROM ingestion_runs WHERE source_id = %s AND status = 'completed'
                   ORDER BY id DESC LIMIT 1""", (sid,)).fetchone()
            post = conn.execute(
                """SELECT count(*), count(DISTINCT document_id), count(DISTINCT role_id),
                          min(posted_date), max(posted_date), count(*) FILTER (WHERE posted_date IS NULL),
                          count(*) FILTER (WHERE is_it_original)
                   FROM job_postings WHERE source_id = %s""", (sid,)).fetchone()
            skills = conn.execute(
                """SELECT count(DISTINCT skill_id) FROM document_skills
                   WHERE document_id IN (SELECT DISTINCT document_id FROM job_postings WHERE source_id = %s)""",
                (sid,)).fetchone()
            no_skill = conn.execute(
                """SELECT count(*) FROM job_postings p WHERE p.source_id = %s AND NOT EXISTS
                   (SELECT 1 FROM document_skills ds WHERE ds.document_id = p.document_id)""", (sid,)).fetchone()[0]
            no_skill_it = conn.execute(
                """SELECT count(*) FROM job_postings p WHERE p.source_id = %s AND p.is_it_original
                   AND NOT EXISTS (SELECT 1 FROM document_skills ds WHERE ds.document_id = p.document_id)""",
                (sid,)).fetchone()[0]
            methods = dict(conn.execute(
                """SELECT ds.method, count(*) FROM document_skills ds
                   WHERE ds.document_id IN (SELECT DISTINCT document_id FROM job_postings WHERE source_id = %s)
                   GROUP BY 1 ORDER BY 1""", (sid,)).fetchall())
            months = conn.execute(
                """SELECT to_char(date_trunc('month', posted_date), 'YYYY-MM'), count(*) FROM job_postings
                   WHERE source_id = %s AND posted_date IS NOT NULL GROUP BY 1 ORDER BY 1""", (sid,)).fetchall()
            out["sources"][key] = {
                "name": name, "is_synthetic": synthetic,
                "latest_run": None if run is None else {
                    "file": run[0], "rows_read": run[2], "rows_inserted": run[3],
                    "rows_duplicate": run[4], "rows_rejected": run[5], "stats": run[6]},
                "postings": post[0], "distinct_texts": post[1], "roles": post[2],
                "date_min": str(post[3]), "date_max": str(post[4]), "missing_date": post[5],
                "original_it_subset": post[6], "distinct_skills_found": skills[0],
                "postings_without_skills": no_skill, "it_subset_without_skills": no_skill_it,
                "skill_rows_by_method": methods,
                "postings_per_month": dict(months),
            }
    return out


def write_report(d: dict) -> None:
    lines = ["# Data quality report", "",
             f"_Generated {d['generated_at']} by `python -m backend.analytics.data_quality` "
             "from the loaded database. All figures are query results._", ""]
    for key, s in d["sources"].items():
        r = s["latest_run"] or {}
        st = r.get("stats") or {}
        lines += [
            f"## {s['name']} (`{key}`){' (synthetic)' if s['is_synthetic'] else ''}", "",
            "| Metric | Value |", "|---|---|",
            f"| Rows read | {r.get('rows_read', 0):,} |",
            f"| Postings stored | {s['postings']:,} |",
            f"| Exact duplicates skipped | {r.get('rows_duplicate', 0):,} |",
            f"| Rows rejected | {r.get('rows_rejected', 0):,} |",
            f"| Probable duplicates (same title, company, location, day): extra copies | "
            f"{st.get('probable_duplicate_extra_copies', 0):,} in {st.get('probable_duplicate_groups', 0):,} groups |",
            f"| Distinct texts (documents) | {s['distinct_texts']:,} |",
            f"| Roles | {s['roles']:,} |",
            f"| Date range | {s['date_min']} to {s['date_max']} |",
            f"| Postings without a date | {s['missing_date']:,} |",
            f"| Postings in the original 32-title IT subset | {s['original_it_subset']:,} |",
            f"| Distinct canonical skills found | {s['distinct_skills_found']:,} |",
            f"| Postings with no recognised skill | {s['postings_without_skills']:,} "
            f"({s['postings_without_skills'] / max(s['postings'], 1):.1%}) |",
            *([f"| …of which in the IT subset | {s['it_subset_without_skills']:,} of "
               f"{s['original_it_subset']:,} ({s['it_subset_without_skills'] / s['original_it_subset']:.1%}). "
               "The rest are non-technical roles; the taxonomy covers technology skills only |"]
              if s["original_it_subset"] else []),
            f"| Skill rows by extraction method | "
            + ", ".join(f"{m}: {n:,}" for m, n in s['skill_rows_by_method'].items()) + " |",
            "",
            "**Rejected rows by reason:** " + (json.dumps({k: v for k, v in st.get("rejected", {}).items() if v}) or "{}"),
            "",
            "**Field warnings (rows kept, field set to NULL or noted):** "
            + json.dumps({k: v for k, v in st.get("warnings", {}).items() if v}),
            "",
            "**Postings per month:** " + ", ".join(f"{m}: {n:,}" for m, n in s["postings_per_month"].items()),
            "",
        ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    data = collect()
    write_report(data)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "postings_per_month"}
                      for k, v in data["sources"].items()}, indent=1, default=str))
