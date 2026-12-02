"""NL2SQL: validator (attacks, lint, parameters), read-only role, rule and LLM generation with repair."""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from backend.nl2sql.validator import MAX_ROWS, UnsafeSQL, validate
from tests.conftest import requires_db
from tests.test_ingestion import db, jobs_row, write_csv  # noqa: F401  (fixture)

# ---------------------------------------------------------------------------- validator

ATTACKS = [
    "SELECT 1; DROP TABLE job_postings",
    "DELETE FROM postings",
    "UPDATE postings SET role = 'x'",
    "INSERT INTO skills VALUES ('x', 'y', 'z')",
    "WITH d AS (DELETE FROM postings RETURNING *) SELECT * FROM d",
    "SELECT * INTO copy_of_postings FROM postings",
    "SELECT pg_sleep(30)",
    "SELECT version()",
    "SELECT current_setting('is_superuser')",
    "SELECT pg_read_file('/etc/passwd')",
    "SELECT * FROM public.job_postings",
    "SELECT * FROM job_postings",
    "SELECT * FROM pg_catalog.pg_roles",
    "SELECT * FROM (SELECT * FROM job_postings) x",
    "SELECT skill FROM skills UNION SELECT usename FROM pg_user",
    "SELECT * FROM generate_series(1, 1000000000)",
    "COPY postings TO '/tmp/out.csv'",
    "SET statement_timeout = 0",
    "GRANT SELECT ON skills TO public",
    "",
]


@pytest.mark.parametrize("sql", ATTACKS)
def test_attacks_are_rejected(sql):
    with pytest.raises(UnsafeSQL):
        validate(sql)


def test_safe_query_is_qualified_parameterised_and_limited():
    v = validate("SELECT skill, count(*) AS n FROM posting_skills WHERE dataset = 'real' AND role = 'Data Engineer' "
                 "AND posted_year = 2023 GROUP BY 1 ORDER BY 2 DESC")
    assert "nl2sql.posting_skills" in v.sql
    assert "'real'" not in v.sql and sorted(v.params.values()) == ["Data Engineer", "real"]
    assert "posted_year = 2023" in v.sql  # numbers stay inline
    assert "GROUP BY 1" in v.sql  # positional reference not turned into a constant
    assert v.sql.endswith(f"LIMIT {MAX_ROWS}")


def test_smaller_limit_is_kept_and_larger_is_capped():
    assert validate("SELECT skill FROM skills LIMIT 5").sql.endswith("LIMIT 5")
    assert validate("SELECT skill FROM skills LIMIT 100000").sql.endswith(f"LIMIT {MAX_ROWS}")


def test_comments_are_stripped():
    v = validate("SELECT skill FROM skills -- ; DROP TABLE x\n")
    assert "DROP" not in v.sql and "--" not in v.sql


def test_stats_views_must_constrain_role():
    with pytest.raises(UnsafeSQL, match="must filter role"):
        validate("SELECT skill, postings FROM skill_stats WHERE dataset = 'real'")
    validate("SELECT skill, postings FROM skill_stats WHERE dataset = 'real' AND role IS NULL")
    validate("SELECT role, sum(postings) FROM skill_stats WHERE dataset = 'real' GROUP BY role")


def test_cte_names_are_allowed_but_not_as_a_bypass():
    validate("WITH t AS (SELECT skill FROM skills) SELECT * FROM t")
    with pytest.raises(UnsafeSQL):
        validate("WITH t AS (SELECT * FROM job_postings) SELECT * FROM t")


# ---------------------------------------------------------------------------- database


@pytest.fixture
def loaded(db, tmp_path):  # noqa: F811
    from backend.analytics.aggregations import compute_all
    from backend.ingestion.extraction import extract_pending
    from backend.ingestion.pipeline import ingest_file
    from backend.ingestion.taxonomy_sync import sync_taxonomy
    from backend.rag import query_processor

    rows = [jobs_row(skills="['python', 'sql']", company_name=f"A{i}", job_country="India") for i in range(3)]
    rows += [jobs_row(skills="['sql']", company_name=f"B{i}") for i in range(2)]
    ingest_file("lukebarousse_data_jobs", write_csv(tmp_path / "j.csv", rows))
    sync_taxonomy()
    extract_pending()
    compute_all()
    query_processor.role_catalog.cache_clear()
    yield db
    query_processor.role_catalog.cache_clear()


@requires_db
def test_readonly_role_sees_views_but_not_tables(loaded):
    from backend.database.connection import get_readonly_engine

    with get_readonly_engine().connect() as c:
        assert c.execute(text("SELECT count(*) FROM nl2sql.postings")).scalar() == 5
        with pytest.raises(DBAPIError, match="permission denied"):
            c.execute(text("SELECT count(*) FROM public.job_postings"))


@requires_db
def test_stats_views_match_counts(loaded):
    from backend.nl2sql.engine import execute

    cols, rows = execute(validate("SELECT skill, postings, share_of_postings_listing_skills FROM skill_stats "
                                  "WHERE dataset = 'real' AND role IS NULL ORDER BY skill"))
    assert rows == [["Python", 3, 0.6], ["SQL", 5, 1]]


@requires_db
def test_rule_generator_answers_and_declines(loaded):
    from backend.nl2sql.engine import answer

    r = answer("What are the top skills for data engineers?")
    assert r["status"] == "ok" and r["generator"] == "rules"
    assert r["rows"][0][0] == "SQL" and r["chart"]["type"] == "bar"
    assert answer("Which countries post the most jobs?")["status"] == "unsupported"


class FakeLLM:
    """First returns an unsafe query, then a good one; explanation invents a number."""
    name, model = "fake", "fake-1"

    def __init__(self):
        self.calls = []

    def complete(self, system, messages, max_tokens=800):
        from backend.rag.llm import LLMResult

        self.calls.append(messages[-1]["content"])
        if "translate questions" in system:
            if len([c for c in self.calls if "previous SQL was rejected" not in c]) == 1 and len(self.calls) == 1:
                return LLMResult("```sql\nSELECT * FROM job_postings\n```", "fake", "fake-1")
            return LLMResult("```sql\nSELECT country, COUNT(*) AS postings FROM postings WHERE dataset = 'real' "
                             "GROUP BY country ORDER BY postings DESC\n```", "fake", "fake-1")
        return LLMResult("India leads with 3 postings, about 42.7% of all jobs.", "fake", "fake-1")


@requires_db
def test_llm_generation_repairs_rejected_sql_and_rejects_invented_numbers(loaded, monkeypatch):
    from backend.nl2sql import engine

    fake = FakeLLM()
    monkeypatch.setattr(engine, "get_provider", lambda: fake)
    r = engine.answer("Which countries have the most postings?")
    assert [a["status"] for a in r["attempts"]] == ["rejected by validator", "ok"]
    assert "previous SQL was rejected" in fake.calls[1]
    assert r["rows"][0] == ["India", 3]
    assert r["explanation_mode"] == "template"  # 42.7% is not in the result
    assert any("42.7%" in w for w in r["warnings"])


def test_mixing_real_and_synthetic_datasets_is_rejected():
    with pytest.raises(UnsafeSQL, match="one dataset per query"):
        validate("SELECT year, skill FROM yearly_skill_stats WHERE role IS NULL AND "
                 "((dataset = 'original_synthetic' AND year < 2023) OR (dataset = 'real' AND year = 2023))")
