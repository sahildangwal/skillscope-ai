"""Schema integrity tests against the migrated test database."""

import datetime as dt

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import Session

from backend.database import models as m
from tests.conftest import requires_db

pytestmark = requires_db

EXPECTED_TABLES = {
    "data_sources", "ingestion_runs", "job_roles", "job_documents", "job_postings",
    "skill_categories", "skills", "skill_aliases", "document_skills",
    "skill_cooccurrences", "monthly_skill_stats", "forecast_runs", "forecast_points",
    "resume_sessions", "recommendation_results",
}


@pytest.fixture
def session(migrated_db):
    engine = create_engine(migrated_db)
    with engine.begin() as conn:  # start from empty tables, whatever ran before
        conn.execute(text("""TRUNCATE data_sources, ingestion_runs, job_roles, job_documents, job_postings,
                             skill_categories, skills, skill_aliases, document_skills, skill_cooccurrences,
                             monthly_skill_stats RESTART IDENTITY CASCADE"""))
    with Session(engine) as s:
        yield s
        s.rollback()
    engine.dispose()


def _source_doc(session):
    src = m.DataSource(key="test_src", name="Test")
    doc = m.JobDocument(content_hash="a" * 64, description_raw="Build pipelines")
    session.add_all([src, doc])
    session.flush()
    return src, doc


def test_all_tables_exist(migrated_db):
    names = set(inspect(create_engine(migrated_db)).get_table_names())
    assert EXPECTED_TABLES <= names


def test_models_match_migrations(migrated_db):
    """Fails if a model changes without a matching Alembic migration."""
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    with create_engine(migrated_db).connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), m.Base.metadata)
    assert diff == []


def test_duplicate_source_record_rejected(session):
    src, doc = _source_doc(session)
    session.add(m.JobPosting(source_id=src.id, source_record_id="42", document_id=doc.id))
    session.flush()
    session.add(m.JobPosting(source_id=src.id, source_record_id="42", document_id=doc.id))
    with pytest.raises(IntegrityError):
        session.flush()


def test_salary_range_check(session):
    src, doc = _source_doc(session)
    session.add(m.JobPosting(source_id=src.id, source_record_id="1", document_id=doc.id,
                             salary_min=100, salary_max=50))
    with pytest.raises(IntegrityError):
        session.flush()


def test_cooccurrence_pair_must_be_ordered(session):
    src, _ = _source_doc(session)
    a, b = m.Skill(canonical_name="Python"), m.Skill(canonical_name="SQL")
    session.add_all([a, b])
    session.flush()
    hi, lo = max(a.id, b.id), min(a.id, b.id)
    session.add(m.SkillCooccurrence(source_id=src.id, skill_a_id=hi, skill_b_id=lo,
                                    posting_count=1, document_count=1))
    with pytest.raises(IntegrityError):
        session.flush()


def test_monthly_stats_unique_with_null_role(session):
    """NULLS NOT DISTINCT: two 'all roles' rows for the same month/skill clash."""
    src, _ = _source_doc(session)
    sk = m.Skill(canonical_name="Python")
    session.add(sk)
    session.flush()
    month = dt.date(2022, 1, 1)
    for _ in range(2):
        session.add(m.MonthlySkillStat(source_id=src.id, month=month, skill_id=sk.id,
                                       role_id=None, posting_count=1, total_postings=10))
    with pytest.raises(IntegrityError):
        session.flush()


def test_extraction_method_checked(session):
    _, doc = _source_doc(session)
    sk = m.Skill(canonical_name="Python")
    session.add(sk)
    session.flush()
    session.add(m.DocumentSkill(document_id=doc.id, skill_id=sk.id, method="guess",
                                confidence=0.5))
    with pytest.raises(IntegrityError):
        session.flush()


def test_readonly_engine_blocks_writes(migrated_db):
    from backend.database.connection import get_readonly_engine

    engine = get_readonly_engine()
    with engine.connect() as conn:
        assert conn.execute(text("SHOW default_transaction_read_only")).scalar() == "on"
        assert conn.execute(text("SHOW statement_timeout")).scalar() == "10s"
        with pytest.raises(DBAPIError, match="read-only transaction"):
            conn.execute(text("CREATE TEMP TABLE should_fail (x int)"))
