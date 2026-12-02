"""Ingestion pipeline tests on small hand-made CSV fixtures (not real data)."""

import json

import pandas as pd
import psycopg
import pytest

from backend.ingestion import sources
from backend.ingestion.sources import SchemaError, get_adapter, parse_experience, parse_salary_k
from tests.conftest import requires_db

KAGGLE_COLS = list(sources.KaggleJobDescriptions.required_columns) + ["Contact Person", "Contact"]


def kaggle_row(job_id, role="Data Engineer", title="Data Engineer", date="2022-03-15",
               skills="ETL Big data technologies (e.g., Hadoop, Spark) SQL", **kw):
    row = {
        "Job Id": job_id, "Experience": "2 to 9 Years", "Qualifications": "B.Tech",
        "Salary Range": "$59K-$99K", "location": "Douglas", "Country": "Isle of Man",
        "latitude": "54.2", "longitude": "-4.5", "Work Type": "Full-Time", "Company Size": "1000",
        "Job Posting Date": date, "Preference": "Both", "Contact Person": "A Person",
        "Contact": "000", "Job Title": title, "Role": role, "Job Portal": "Indeed",
        "Job Description": f"{role}s build pipelines.", "Benefits": "{'Health Insurance, 401(k)'}",
        "skills": skills, "Responsibilities": "Design ETL processes.", "Company": "Acme",
        "Company Profile": '{"Sector":"Tech","Industry":"Software","CEO":"X"}',
    }
    row.update(kw)
    return row


def jobs_row(title="Data Engineer", skills="['python', 'sql', 'flow']", date="2023-02-01 10:00:00", **kw):
    row = {
        "job_title_short": title, "job_title": f"Senior {title}", "job_location": "Austin, TX",
        "job_via": "via LinkedIn", "job_schedule_type": "Full-time", "job_work_from_home": "False",
        "search_location": "Texas", "job_posted_date": date, "job_no_degree_mention": "True",
        "job_health_insurance": "False", "job_country": "United States", "salary_rate": None,
        "salary_year_avg": None, "salary_hour_avg": None, "company_name": "Acme",
        "job_skills": skills, "job_type_skills": None,
    }
    row.update(kw)
    return row


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------- pure parsing


def test_parsers():
    assert parse_experience("5 to 15 Years") == (5, 15)
    assert parse_experience("15 to 5 Years") == (None, None)
    assert parse_experience(None) == (None, None)
    assert parse_salary_k("$59K-$99K") == (59000.0, 99000.0)
    assert parse_salary_k("negotiable") == (None, None)
    assert sources.parse_skill_list("['python', 'sql']") == ["python", "sql"]
    assert sources.parse_skill_list("[python") is None


def test_kaggle_transform_rejects_and_parses():
    df = pd.DataFrame([kaggle_row("1"), kaggle_row("not-a-number"),
                       kaggle_row("3", latitude="999", **{"Salary Range": "?"})]).astype(str)
    res = get_adapter("kaggle_job_descriptions").transform(df)
    assert res.rejected["missing_or_invalid_job_id"] == 1
    assert len(res.records) == 2
    r = res.records.iloc[0]
    assert (r.salary_min, r.salary_max, r.salary_currency) == (59000.0, 99000.0, "USD")
    assert (r.experience_min_years, r.experience_max_years) == (2, 9)
    extra = json.loads(r.extra)
    assert extra["company_profile"] == {"sector": "Tech", "industry": "Software"}
    assert "contact" not in json.dumps(extra).lower()  # personal fields are not loaded
    assert res.warnings["invalid_coordinates"] == 1 and res.warnings["unparsed_salary"] == 1


def test_missing_columns_detected():
    with pytest.raises(SchemaError, match="Job Id"):
        get_adapter("kaggle_job_descriptions").check_columns(["Role", "skills"])


def test_data_jobs_row_ids_are_stable_and_detect_exact_duplicates():
    df = pd.DataFrame([jobs_row(), jobs_row(), jobs_row(company_name="Other")]).astype(str)
    recs = get_adapter("lukebarousse_data_jobs").transform(df).records
    ids = recs["source_record_id"].tolist()
    assert ids[0] == ids[1] != ids[2]


# ---------------------------------------------------------------------------- database pipeline


@pytest.fixture
def db(migrated_db):
    with psycopg.connect(migrated_db.replace("+psycopg", "")) as conn:
        conn.execute("""TRUNCATE data_sources, ingestion_runs, job_roles, job_documents, job_postings,
                        skill_categories, skills, skill_aliases, document_skills, skill_cooccurrences,
                        monthly_skill_stats RESTART IDENTITY CASCADE""")
        conn.commit()
        yield conn


def q(conn, sql, *args):
    return conn.execute(sql, args).fetchall()


@requires_db
def test_schema_error_writes_nothing(db, tmp_path):
    from backend.ingestion.pipeline import ingest_file

    bad = write_csv(tmp_path / "bad.csv", [{"Role": "x"}])
    with pytest.raises(SchemaError):
        ingest_file("kaggle_job_descriptions", bad)
    assert q(db, "SELECT count(*) FROM ingestion_runs")[0][0] == 0


@requires_db
def test_ingest_is_idempotent_and_dedupes_texts(db, tmp_path):
    from backend.ingestion.pipeline import ingest_file

    f = write_csv(tmp_path / "k.csv", [kaggle_row(str(i)) for i in range(1, 6)] + [kaggle_row("99", role="DBA")])
    s1 = ingest_file("kaggle_job_descriptions", f, chunk_size=4)
    assert (s1.rows_read, s1.rows_inserted, s1.rows_duplicate) == (6, 6, 0)
    assert q(db, "SELECT count(*) FROM job_documents")[0][0] == 2  # 5 identical texts + 1 other
    assert ingest_file("kaggle_job_descriptions", f).skipped  # same file: skipped
    s3 = ingest_file("kaggle_job_descriptions", f, force=True)
    assert (s3.rows_inserted, s3.rows_duplicate) == (0, 6)
    assert q(db, "SELECT count(*) FROM job_postings")[0][0] == 6


@requires_db
def test_failed_run_resumes_from_last_committed_chunk(db, tmp_path):
    from backend.ingestion.pipeline import ingest_file

    f = write_csv(tmp_path / "k.csv", [kaggle_row(str(i)) for i in range(1, 8)])
    with pytest.raises(RuntimeError, match="simulated"):
        ingest_file("kaggle_job_descriptions", f, chunk_size=3, _fail_after_chunks=1)
    run = q(db, "SELECT id, status, last_committed_row FROM ingestion_runs")[0]
    assert run[1:] == ("failed", 3)
    assert q(db, "SELECT count(*) FROM job_postings")[0][0] == 3
    s = ingest_file("kaggle_job_descriptions", f, chunk_size=3)
    assert s.run_id == run[0] and s.resumed_from_row == 3
    assert (s.rows_read, s.rows_inserted, s.rows_duplicate) == (7, 7, 0)
    assert q(db, "SELECT count(*) FROM job_postings")[0][0] == 7


@requires_db
def test_extraction_is_incremental_and_aggregates_are_correct(db, tmp_path):
    from backend.analytics.aggregations import compute_all
    from backend.ingestion.extraction import extract_pending
    from backend.ingestion.pipeline import ingest_file
    from backend.ingestion.taxonomy_sync import sync_taxonomy

    f1 = write_csv(tmp_path / "j1.csv", [
        jobs_row(skills="['python', 'sql']"), jobs_row(skills="['python', 'sql']", company_name="B"),
        jobs_row(skills="['python']", company_name="C"),
        jobs_row(skills="['sql']", company_name="D", job_posted_date="2023-03-05 09:00:00"),
    ])
    ingest_file("lukebarousse_data_jobs", f1)
    sync_taxonomy()
    first = extract_pending()
    assert first["token_list_documents"] == 3  # 3 distinct skill lists
    f2 = write_csv(tmp_path / "j2.csv", [jobs_row(skills="['python', 'flow']", company_name="E")])
    ingest_file("lukebarousse_data_jobs", f2)
    second = extract_pending()
    assert second["token_list_documents"] == 1  # only the new text is processed
    assert second["unmapped_tokens"] == {"flow": 1}

    compute_all()
    rows = dict(q(db, """SELECT s.canonical_name, m.posting_count || '/' || m.total_postings
                        FROM monthly_skill_stats m JOIN skills s ON s.id = m.skill_id
                        WHERE m.role_id IS NULL AND m.month = '2023-02-01'"""))
    assert rows == {"Python": "4/4", "SQL": "2/4"}
    pair = q(db, """SELECT c.posting_count, c.document_count FROM skill_cooccurrences c
                    JOIN skills a ON a.id = c.skill_a_id JOIN skills b ON b.id = c.skill_b_id
                    WHERE a.canonical_name IN ('Python', 'SQL') AND b.canonical_name IN ('Python', 'SQL')""")
    assert pair == [(2, 1)]  # 2 postings share one document mentioning both


# ---------------------------------------------------------------------------- API


@requires_db
def test_upload_api_validates_then_ingests_in_background(db, tmp_path):
    from fastapi.testclient import TestClient

    from backend.main import app

    good = write_csv(tmp_path / "jobs.csv", [jobs_row(), jobs_row(company_name="B")])
    bad = write_csv(tmp_path / "bad.csv", [{"job_title": "x"}])
    with TestClient(app) as client:
        r = client.post("/api/ingestion/upload", data={"source": "lukebarousse_data_jobs"},
                        files={"file": ("bad.csv", bad.read_bytes(), "text/csv")})
        assert r.status_code == 422 and "missing required columns" in r.json()["detail"]
        r = client.post("/api/ingestion/upload", data={"source": "lukebarousse_data_jobs"},
                        files={"file": ("x.txt", b"a,b", "text/plain")})
        assert r.status_code == 415
        r = client.post("/api/ingestion/upload", data={"source": "lukebarousse_data_jobs"},
                        files={"file": ("jobs.csv", good.read_bytes(), "text/csv")})
        assert r.status_code == 202
        run_id = r.json()["run_id"]
        # TestClient runs background tasks before returning control.
        run = client.get(f"/api/ingestion/runs/{run_id}").json()
        assert run["status"] == "completed" and run["rows_inserted"] == 2
        assert client.get("/api/ingestion/runs/999999").status_code == 404
    assert q(db, "SELECT count(*) FROM document_skills WHERE method = 'source'")[0][0] > 0
