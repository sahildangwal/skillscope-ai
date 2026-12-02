# Data engineering: ingestion, ETL and storage

Code: `backend/ingestion/`, `backend/analytics/aggregations.py` · Schema: `backend/database/models.py`

## Pipeline

```
CSV ──► source adapter ──► validation ──► staging (COPY) ──► merge ──► job_postings / job_documents / job_roles
            │                  │                                              │
            │                  └─ rejected rows counted by reason             ▼
            └─ schema check before anything is written            NLP extraction (new documents only)
                                                                              │
                                                                              ▼
                                                             monthly_skill_stats · skill_cooccurrences
```

| Stage | Command | Incremental behaviour |
|---|---|---|
| Ingest | `python -m backend.ingestion.pipeline ingest --source <key> [--file f.csv]` | Same file (SHA-256) is skipped; postings are unique per (source, record id) |
| Extract | `python -m backend.ingestion.pipeline extract` | Only documents with `extracted_at IS NULL` |
| Aggregate | `python -m backend.ingestion.pipeline aggregate` | Rebuilt per source with set-based SQL |
| Everything | `python -m backend.ingestion.pipeline all` | |
| API | `POST /api/ingestion/upload` (CSV + source key), `GET /api/ingestion/runs/{id}` | Same guarantees; runs in the background |

## Sources and adapters

Each dataset has an adapter (`backend/ingestion/sources.py`) that declares its required columns and maps rows to one
canonical record. Adding a dataset means adding an adapter.

| Adapter | Record ID | Text | Notes |
|---|---|---|---|
| `kaggle_job_descriptions` | `Job Id` | description, skills, responsibilities (free text) | Personal contact fields (`Contact Person`, `Contact`) are **not loaded**. Parsed: experience range, salary range, coordinates, benefits, company sector/industry |
| `lukebarousse_data_jobs` | SHA-256 of the full row (the dataset has no ID; exact duplicate rows get the same ID) | skill token list from the provider | Remote / degree / insurance flags and salary averages are kept in `extra` |

## Validation and data quality

* **Schema:** missing required columns raise `SchemaError` before anything is written; the API returns HTTP 422.
* **Row rejection:** rows without a usable ID or without any text are rejected and counted by reason.
* **Field warnings:** unparseable values become NULL and are counted, e.g. unparsed salary, invalid coordinates,
  malformed skill lists, missing dates.
* **Duplicates:**
  * *Exact duplicates* (same source record ID) are skipped and counted.
  * *Identical texts* are stored once in `job_documents`.
  * *Probable duplicates* (same title, company, location and day, e.g. one job on several boards) are kept but counted
    in the run's stats.
* Every run's counts are stored in `ingestion_runs` (`rows_read`, `rows_inserted`, `rows_duplicate`,
  `rows_rejected`, `stats`).

## Reliability

* **Exactly-once chunks:** each chunk (default 50,000 rows) is staged with `COPY` into temporary tables, merged with
  `INSERT … ON CONFLICT DO NOTHING`, and committed **in the same transaction** as the run's `last_committed_row`.
  A crash loses at most the uncommitted chunk, and re-running resumes there. This is covered by a test that simulates
  a crash.
* **Idempotency:** re-loading a file changes nothing. With `--force` every row is reported as a duplicate.
* **Raw and clean text** are both stored (`*_raw`, `*_clean`).

## Storage design

* `job_documents` holds each distinct text once. The original dataset's 1.6M postings share 376 texts, so NLP runs
  376 times instead of 1.6M times (the original notebook spent 35 minutes on this).
* `document_skills` records every extracted skill with `method` (`rule`, `context`, `semantic`, or `source` for
  provider-supplied skills), confidence, field and evidence text.
* `monthly_skill_stats` stores `posting_count` **and** `total_postings` per month (overall and per role), so shares
  always use the correct denominator. This fixes the original analysis's partial-year bias.
* `skill_cooccurrences` stores pair counts per source, both as postings and as distinct texts.
* Indexes cover the analytical access paths: (source, date), role, document, skill, (skill, month), and a partial
  index on unprocessed documents.
