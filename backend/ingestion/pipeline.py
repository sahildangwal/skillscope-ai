"""Batch ingestion pipeline: CSV -> validated canonical records -> PostgreSQL.

Guarantees
----------
* **Idempotent.** Postings are keyed by (source, source_record_id); re-loading a
  file inserts nothing twice. Identical texts are stored once (content hash).
* **Resumable.** Each chunk is committed in the same transaction as the run's
  progress marker (``ingestion_runs.last_committed_row``). After a crash, running
  the same file again resumes at the first uncommitted row.
* **Incremental.** A file already fully ingested (same SHA-256) is skipped. NLP
  extraction only processes documents whose ``extracted_at`` is NULL, so adding
  a new file only processes its new texts.

Usage
-----
    python -m backend.ingestion.pipeline ingest  --source kaggle_job_descriptions --file data/raw/...csv
    python -m backend.ingestion.pipeline extract            # NLP for new documents
    python -m backend.ingestion.pipeline aggregate          # monthly stats + co-occurrence
    python -m backend.ingestion.pipeline all                # both datasets, end to end
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import psycopg

from backend.config import get_settings
from backend.database.connection import psycopg_dsn
from backend.ingestion.sources import CANONICAL_COLUMNS, SourceAdapter, get_adapter
from backend.preprocessing.cleaner import content_hash

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 50_000

DEFAULT_FILES = {
    "kaggle_job_descriptions": "data/raw/kaggle_job_descriptions/job_descriptions.csv",
    "lukebarousse_data_jobs": "data/raw/lukebarousse_data_jobs/data_jobs.csv",
}

_STAGING_DDL = """
CREATE TEMP TABLE IF NOT EXISTS stg_documents (
    content_hash text PRIMARY KEY, description_raw text, skills_raw text,
    responsibilities_raw text, skills_format text
) ON COMMIT DELETE ROWS;
CREATE TEMP TABLE IF NOT EXISTS stg_postings (
    source_record_id text, content_hash text, role_name text, job_title text,
    posted_date date, work_type text, experience_min_years smallint,
    experience_max_years smallint, qualification text, salary_min numeric,
    salary_max numeric, salary_currency text, company text, company_size integer,
    country text, location text, latitude double precision, longitude double precision,
    job_portal text, is_it_original boolean, extra jsonb
) ON COMMIT DELETE ROWS;
"""
_POSTING_COLS = [
    "source_record_id", "content_hash", "role_name", "job_title", "posted_date", "work_type",
    "experience_min_years", "experience_max_years", "qualification", "salary_min", "salary_max",
    "salary_currency", "company", "company_size", "country", "location", "latitude", "longitude",
    "job_portal", "is_it_original", "extra",
]
_DOC_COLS = ["content_hash", "description_raw", "skills_raw", "responsibilities_raw", "skills_format"]


def file_sha256(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class RunSummary:
    run_id: int
    source: str
    status: str
    rows_read: int = 0
    rows_inserted: int = 0
    rows_duplicate: int = 0
    rows_rejected: int = 0
    resumed_from_row: int = 0
    skipped: bool = False
    stats: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------- source & run bookkeeping


def ensure_source(conn: psycopg.Connection, adapter: SourceAdapter) -> int:
    row = conn.execute(
        """INSERT INTO data_sources (key, name, description, url, is_synthetic)
           VALUES (%s, %s, %s, %s, %s)
           ON CONFLICT (key) DO UPDATE SET name = EXCLUDED.name, description = EXCLUDED.description,
               url = EXCLUDED.url, is_synthetic = EXCLUDED.is_synthetic
           RETURNING id""",
        (adapter.key, adapter.name, adapter.description, adapter.url, adapter.is_synthetic),
    ).fetchone()
    return row[0]


def start_run(source_key: str, path: Path, force: bool = False) -> tuple[int, int, bool]:
    """Create or resume a run. Returns (run_id, resume_from_row, already_complete)."""
    adapter = get_adapter(source_key)
    header = pd.read_csv(path, nrows=0).columns.tolist()
    adapter.check_columns(header)  # raises SchemaError before anything is written
    sha = file_sha256(path)
    with psycopg.connect(psycopg_dsn()) as conn:
        source_id = ensure_source(conn, adapter)
        prev = conn.execute(
            """SELECT id, status, last_committed_row FROM ingestion_runs
               WHERE source_id = %s AND file_sha256 = %s ORDER BY id DESC LIMIT 1""",
            (source_id, sha),
        ).fetchone()
        if prev and prev[1] == "completed" and not force:
            return prev[0], 0, True
        if prev and prev[1] in ("running", "failed") and not force:
            conn.execute("UPDATE ingestion_runs SET status = 'running', error_message = NULL WHERE id = %s",
                         (prev[0],))
            return prev[0], prev[2], False
        run_id = conn.execute(
            """INSERT INTO ingestion_runs (source_id, file_name, file_sha256, status, rows_read,
                   rows_inserted, rows_duplicate, rows_rejected, last_committed_row, stats)
               VALUES (%s, %s, %s, 'running', 0, 0, 0, 0, 0, '{}') RETURNING id""",
            (source_id, path.name, sha),
        ).fetchone()[0]
        return run_id, 0, False


# ---------------------------------------------------------------------------- loading


def _rows(df: pd.DataFrame, cols: list[str]):
    clean = df[cols].astype(object).where(df[cols].notna(), None)
    return clean.itertuples(index=False, name=None)


def _load_chunk(conn: psycopg.Connection, source_id: int, records: pd.DataFrame) -> tuple[int, int]:
    """Stage one chunk and merge it. Returns (inserted, duplicates)."""
    records = records.copy()
    records["content_hash"] = [
        content_hash(f, d, s, r)
        for f, d, s, r in zip(records["skills_format"], records["description_raw"],
                              records["skills_raw"], records["responsibilities_raw"])
    ]
    docs = records.drop_duplicates("content_hash")
    with conn.cursor() as cur:
        cur.execute(_STAGING_DDL)
        with cur.copy(f"COPY stg_documents ({', '.join(_DOC_COLS)}) FROM STDIN") as cp:
            for row in _rows(docs, _DOC_COLS):
                cp.write_row(row)
        with cur.copy(f"COPY stg_postings ({', '.join(_POSTING_COLS)}) FROM STDIN") as cp:
            for row in _rows(records, _POSTING_COLS):
                cp.write_row(row)
        cur.execute(
            f"""INSERT INTO job_documents ({', '.join(_DOC_COLS)})
                SELECT {', '.join(_DOC_COLS)} FROM stg_documents
                ON CONFLICT (content_hash) DO NOTHING"""
        )
        cur.execute(
            """INSERT INTO job_roles (name) SELECT DISTINCT role_name FROM stg_postings
               WHERE role_name IS NOT NULL ON CONFLICT (name) DO NOTHING"""
        )
        cols = [c for c in _POSTING_COLS if c not in ("content_hash", "role_name")]
        cur.execute(
            f"""INSERT INTO job_postings (source_id, document_id, role_id, {', '.join(cols)})
                SELECT %s, d.id, r.id, {', '.join('s.' + c for c in cols)}
                FROM stg_postings s
                JOIN job_documents d ON d.content_hash = s.content_hash
                LEFT JOIN job_roles r ON r.name = s.role_name
                ON CONFLICT (source_id, source_record_id) DO NOTHING""",
            (source_id,),
        )
        inserted = cur.rowcount
    return inserted, len(records) - inserted


def ingest_file(
    source_key: str,
    path: Path | str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    limit: int | None = None,
    force: bool = False,
    run_id: int | None = None,
    _fail_after_chunks: int | None = None,  # test hook: simulate a crash
) -> RunSummary:
    path = Path(path)
    adapter = get_adapter(source_key)
    if run_id is None:
        run_id, resume_from, done = start_run(source_key, path, force=force)
    else:
        resume_from, done = _run_offset(run_id), False
    if done:
        logger.info("%s already fully ingested (run %s); skipping", path.name, run_id)
        return RunSummary(run_id=run_id, source=source_key, status="completed", skipped=True)

    summary = RunSummary(run_id=run_id, source=source_key, status="running", resumed_from_row=resume_from)
    rejected, warnings = Counter(), Counter()
    started = time.monotonic()
    logger.info("Ingesting %s as %s (run %s, resume from row %s)", path.name, source_key, run_id, resume_from)

    with psycopg.connect(psycopg_dsn()) as conn:
        source_id = conn.execute(
            "SELECT source_id, stats FROM ingestion_runs WHERE id = %s", (run_id,)
        ).fetchone()
        source_id, prior_stats = source_id[0], source_id[1] or {}
        rejected.update(prior_stats.get("rejected", {}))
        warnings.update(prior_stats.get("warnings", {}))
        reader = pd.read_csv(
            path,
            chunksize=chunk_size,
            skiprows=range(1, resume_from + 1) if resume_from else None,
            nrows=(limit - resume_from) if limit else None,
            dtype=str,
            keep_default_na=True,
        )
        offset = resume_from
        try:
            for n_chunk, chunk in enumerate(reader, start=1):
                if _fail_after_chunks is not None and n_chunk > _fail_after_chunks:
                    raise RuntimeError("simulated failure")
                result = adapter.transform(chunk)
                inserted, dupes = _load_chunk(conn, source_id, result.records)
                offset += len(chunk)
                rejected.update(result.rejected)
                warnings.update(result.warnings)
                n_rej = sum(result.rejected.values())
                conn.execute(
                    """UPDATE ingestion_runs SET rows_read = %s,
                           rows_inserted = rows_inserted + %s, rows_duplicate = rows_duplicate + %s,
                           rows_rejected = rows_rejected + %s, last_committed_row = %s,
                           stats = %s WHERE id = %s""",
                    (offset, inserted, dupes, n_rej, offset,
                     json.dumps({"rejected": dict(+rejected), "warnings": dict(+warnings)}), run_id),
                )
                conn.commit()  # chunk + progress marker are atomic
                rate = (offset - resume_from) / max(time.monotonic() - started, 1e-9)
                logger.info("  run %s: %s rows committed (+%s new, %s dup, %s rejected) %.0f rows/s",
                            run_id, f"{offset:,}", inserted, dupes, n_rej, rate)
        except Exception as exc:
            conn.rollback()
            conn.execute("UPDATE ingestion_runs SET status = 'failed', error_message = %s WHERE id = %s",
                         (f"{type(exc).__name__}: {exc}"[:2000], run_id))
            conn.commit()
            logger.error("Run %s failed at row %s: %s (re-run to resume)", run_id, offset, exc)
            raise

        dup_stats = probable_duplicates(conn, source_id)
        stats = {"rejected": dict(+rejected), "warnings": dict(+warnings), **dup_stats,
                 "elapsed_seconds": round(time.monotonic() - started, 1)}
        row = conn.execute(
            """UPDATE ingestion_runs SET status = 'completed', finished_at = now(), stats = %s
               WHERE id = %s RETURNING rows_read, rows_inserted, rows_duplicate, rows_rejected""",
            (json.dumps(stats), run_id),
        ).fetchone()
        conn.commit()
    summary.status = "completed"
    summary.rows_read, summary.rows_inserted, summary.rows_duplicate, summary.rows_rejected = row
    summary.stats = stats
    logger.info("Run %s completed: %s", run_id, summary)
    return summary


def _run_offset(run_id: int) -> int:
    with psycopg.connect(psycopg_dsn()) as conn:
        return conn.execute("SELECT last_committed_row FROM ingestion_runs WHERE id = %s",
                            (run_id,)).fetchone()[0]


def probable_duplicates(conn: psycopg.Connection, source_id: int) -> dict:
    """Postings that are distinct records but very likely the same job advertised
    more than once (same title, company, location and posting day, e.g. on
    several job boards). They are kept and reported, not deleted."""
    row = conn.execute(
        """SELECT count(*) AS groups, coalesce(sum(n - 1), 0) AS extra_copies FROM (
               SELECT count(*) AS n FROM job_postings
               WHERE source_id = %s AND job_title IS NOT NULL AND company IS NOT NULL
               GROUP BY lower(job_title), lower(company), location, posted_date
               HAVING count(*) > 1) g""",
        (source_id,),
    ).fetchone()
    return {"probable_duplicate_groups": int(row[0]), "probable_duplicate_extra_copies": int(row[1])}


# ---------------------------------------------------------------------------- CLI


def main() -> None:
    from backend.logging_config import configure_logging

    parser = argparse.ArgumentParser(description="SkillScope ingestion pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="load one CSV file")
    p_ing.add_argument("--source", required=True)
    p_ing.add_argument("--file", type=Path)
    p_ing.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p_ing.add_argument("--limit", type=int)
    p_ing.add_argument("--force", action="store_true", help="re-run even if this file was ingested")
    p_ext = sub.add_parser("extract", help="taxonomy sync + NLP extraction for new documents")
    p_ext.add_argument("--reset", action="store_true", help="re-extract every document")
    sub.add_parser("aggregate", help="recompute monthly statistics and co-occurrences")
    sub.add_parser("all", help="ingest both default datasets, extract, aggregate")
    args = parser.parse_args()
    configure_logging(get_settings().log_level)

    from backend.analytics.aggregations import compute_all
    from backend.ingestion.extraction import extract_pending
    from backend.ingestion.taxonomy_sync import sync_taxonomy

    if args.cmd == "ingest":
        path = args.file or Path(DEFAULT_FILES[args.source])
        print(ingest_file(args.source, path, args.chunk_size, args.limit, args.force))
    elif args.cmd == "extract":
        sync_taxonomy()
        print(extract_pending(reset=args.reset))
    elif args.cmd == "aggregate":
        print(compute_all())
    else:
        for key, rel in DEFAULT_FILES.items():
            print(ingest_file(key, Path(rel)))
        sync_taxonomy()
        print(extract_pending())
        print(compute_all())


if __name__ == "__main__":
    main()
