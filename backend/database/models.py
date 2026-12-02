"""Relational schema for SkillScope AI (PostgreSQL).

Design notes
------------
* **Multi-source.** Every posting belongs to a ``DataSource`` (e.g. the original
  synthetic Kaggle dataset, a real-world dataset). Analytics always filter or
  group by source, so results from different datasets are never silently mixed.
* **Text de-duplication.** Posting text (description, skills, responsibilities)
  lives in ``JobDocument`` keyed by a content hash. Identical texts are stored,
  cleaned, skill-extracted and embedded once. The original dataset has 1.6M
  postings but only 376 distinct texts; real datasets have mostly unique texts.
  Both cases use the same code path.
* **Raw and clean text are both kept** (``*_raw`` / ``*_clean``).
* **Incremental processing.** Re-ingesting a file is idempotent
  (``uq_job_postings_source_record``); ``JobDocument.extracted_at`` marks which
  documents still need NLP, so only new documents are processed.
* **Resumes are not stored.** ``ResumeSession`` keeps only derived, structured
  results (skills found, scores), never the uploaded file or its text.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

# "source": skills supplied by the dataset itself (e.g. data_jobs.job_skills),
# normalised through the taxonomy.
EXTRACTION_METHODS = ("baseline", "rule", "context", "semantic", "source")
SKILLS_FORMATS = ("text", "token_list")


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map = {dict[str, Any]: JSONB, list[Any]: JSONB}


def _created_at() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


# --------------------------------------------------------------------------- sources


class DataSource(Base):
    __tablename__ = "data_sources"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    key: Mapped[str] = mapped_column(String(64), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text)
    url: Mapped[str | None] = mapped_column(Text)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = _created_at()


class IngestionRun(Base):
    """One attempt to load one file. Supports resuming after interruption."""

    __tablename__ = "ingestion_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'completed', 'failed')", name="status_valid"
        ),
        Index(None, "source_id", "file_sha256"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"))
    file_name: Mapped[str] = mapped_column(Text)
    file_sha256: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), default="running")
    started_at: Mapped[datetime] = _created_at()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    rows_read: Mapped[int] = mapped_column(BigInteger, default=0)
    rows_inserted: Mapped[int] = mapped_column(BigInteger, default=0)
    rows_duplicate: Mapped[int] = mapped_column(BigInteger, default=0)
    rows_rejected: Mapped[int] = mapped_column(BigInteger, default=0)
    # Number of source rows fully committed; a resumed run skips this many.
    last_committed_row: Mapped[int] = mapped_column(BigInteger, default=0)
    error_message: Mapped[str | None] = mapped_column(Text)
    stats: Mapped[dict[str, Any] | None]

    source: Mapped[DataSource] = relationship()


# --------------------------------------------------------------------------- postings


class JobRole(Base):
    __tablename__ = "job_roles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(300), unique=True)


class JobDocument(Base):
    """A distinct posting text, shared by every posting with identical content."""

    __tablename__ = "job_documents"
    __table_args__ = (
        CheckConstraint(
            "skills_format IN (" + ", ".join(f"'{f}'" for f in SKILLS_FORMATS) + ")",
            name="skills_format_valid",
        ),
        Index(None, "extracted_at", postgresql_where="extracted_at IS NULL"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    content_hash: Mapped[str] = mapped_column(String(64), unique=True)
    description_raw: Mapped[str | None] = mapped_column(Text)
    skills_raw: Mapped[str | None] = mapped_column(Text)
    # 'text': free text to run NLP extraction on; 'token_list': a JSON list of
    # skill tokens already extracted by the data provider.
    skills_format: Mapped[str] = mapped_column(String(16), default="text", server_default="text")
    responsibilities_raw: Mapped[str | None] = mapped_column(Text)
    description_clean: Mapped[str | None] = mapped_column(Text)
    skills_clean: Mapped[str | None] = mapped_column(Text)
    responsibilities_clean: Mapped[str | None] = mapped_column(Text)
    cleaned_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    extracted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    embedded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _created_at()


class JobPosting(Base):
    __tablename__ = "job_postings"
    __table_args__ = (
        UniqueConstraint("source_id", "source_record_id", name="uq_job_postings_source_record"),
        CheckConstraint(
            "experience_min_years IS NULL OR experience_max_years IS NULL "
            "OR experience_min_years <= experience_max_years",
            name="experience_range",
        ),
        CheckConstraint(
            "salary_min IS NULL OR salary_max IS NULL OR salary_min <= salary_max",
            name="salary_range",
        ),
        Index(None, "source_id", "posted_date"),
        Index(None, "role_id"),
        Index(None, "document_id"),
        Index(None, "source_id", "is_it_original"),
        # Covering index for the analytical "postings per document" aggregation.
        Index("ix_job_postings_analytics", "source_id", "role_id", "document_id",
              postgresql_include=["is_it_original", "posted_date"]),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"))
    source_record_id: Mapped[str] = mapped_column(String(128))
    ingestion_run_id: Mapped[int | None] = mapped_column(ForeignKey("ingestion_runs.id"))
    document_id: Mapped[int] = mapped_column(ForeignKey("job_documents.id"))
    role_id: Mapped[int | None] = mapped_column(ForeignKey("job_roles.id"))

    job_title: Mapped[str | None] = mapped_column(String(300))
    posted_date: Mapped[date | None] = mapped_column(Date)
    work_type: Mapped[str | None] = mapped_column(String(50))
    experience_min_years: Mapped[int | None] = mapped_column(SmallInteger)
    experience_max_years: Mapped[int | None] = mapped_column(SmallInteger)
    qualification: Mapped[str | None] = mapped_column(String(100))
    salary_min: Mapped[float | None] = mapped_column(Numeric(12, 2))
    salary_max: Mapped[float | None] = mapped_column(Numeric(12, 2))
    salary_currency: Mapped[str | None] = mapped_column(String(8))
    company: Mapped[str | None] = mapped_column(String(300))
    company_size: Mapped[int | None] = mapped_column(Integer)
    country: Mapped[str | None] = mapped_column(String(100))
    location: Mapped[str | None] = mapped_column(String(200))
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    job_portal: Mapped[str | None] = mapped_column(String(100))
    # Membership of the original project's 32-title IT subset (kept for comparability).
    is_it_original: Mapped[bool] = mapped_column(Boolean, default=False)
    # Source-specific fields that have no dedicated column.
    extra: Mapped[dict[str, Any] | None]
    created_at: Mapped[datetime] = _created_at()

    source: Mapped[DataSource] = relationship()
    document: Mapped[JobDocument] = relationship()
    role: Mapped[JobRole | None] = relationship()


# --------------------------------------------------------------------------- skills


class SkillCategory(Base):
    __tablename__ = "skill_categories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    description: Mapped[str | None] = mapped_column(Text)


class Skill(Base):
    """A canonical (normalised) skill in the taxonomy."""

    __tablename__ = "skills"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    canonical_name: Mapped[str] = mapped_column(String(150), unique=True)
    category_id: Mapped[int | None] = mapped_column(ForeignKey("skill_categories.id"))
    description: Mapped[str | None] = mapped_column(Text)
    # Where the entry came from, e.g. 'curated'. Distinguishes taxonomy knowledge
    # from relationships observed in the data.
    taxonomy_source: Mapped[str] = mapped_column(String(50), default="curated")

    category: Mapped[SkillCategory | None] = relationship()
    aliases: Mapped[list[SkillAlias]] = relationship(
        back_populates="skill", cascade="all, delete-orphan"
    )


class SkillAlias(Base):
    __tablename__ = "skill_aliases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    skill_id: Mapped[int] = mapped_column(ForeignKey("skills.id", ondelete="CASCADE"))
    alias: Mapped[str] = mapped_column(String(150), unique=True)  # stored lower-case

    skill: Mapped[Skill] = relationship(back_populates="aliases")


class DocumentSkill(Base):
    """A skill extracted from a document, by a given method, with evidence."""

    __tablename__ = "document_skills"
    __table_args__ = (
        CheckConstraint(
            "method IN (" + ", ".join(f"'{m}'" for m in EXTRACTION_METHODS) + ")",
            name="method_valid",
        ),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="confidence_range"),
        Index(None, "skill_id"),
    )

    document_id: Mapped[int] = mapped_column(
        ForeignKey("job_documents.id", ondelete="CASCADE"), primary_key=True
    )
    skill_id: Mapped[int] = mapped_column(
        ForeignKey("skills.id", ondelete="CASCADE"), primary_key=True
    )
    method: Mapped[str] = mapped_column(String(16), primary_key=True)
    confidence: Mapped[float] = mapped_column(Float)
    field: Mapped[str | None] = mapped_column(String(32))  # which text field matched
    evidence: Mapped[str | None] = mapped_column(Text)  # matched span, for citations


class DocumentSkillSet(Base):
    """Distinct (document, skill) pairs regardless of extraction method.
    Derived from document_skills during aggregation; used by analytics joins."""

    __tablename__ = "document_skill_set"
    __table_args__ = (Index(None, "skill_id"),)

    document_id: Mapped[int] = mapped_column(
        ForeignKey("job_documents.id", ondelete="CASCADE"), primary_key=True)
    skill_id: Mapped[int] = mapped_column(ForeignKey("skills.id", ondelete="CASCADE"), primary_key=True)


class SkillCooccurrence(Base):
    __tablename__ = "skill_cooccurrences"
    __table_args__ = (
        UniqueConstraint("source_id", "skill_a_id", "skill_b_id"),
        CheckConstraint("skill_a_id < skill_b_id", name="ordered_pair"),
        Index(None, "skill_b_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"))
    skill_a_id: Mapped[int] = mapped_column(ForeignKey("skills.id", ondelete="CASCADE"))
    skill_b_id: Mapped[int] = mapped_column(ForeignKey("skills.id", ondelete="CASCADE"))
    posting_count: Mapped[int] = mapped_column(BigInteger)
    document_count: Mapped[int] = mapped_column(Integer)
    computed_at: Mapped[datetime] = _created_at()


class MonthlySkillStat(Base):
    """Posting counts per skill per month (optionally per role), with the
    denominator stored alongside so shares are never computed from partial data."""

    __tablename__ = "monthly_skill_stats"
    __table_args__ = (
        UniqueConstraint(
            "source_id", "month", "skill_id", "role_id", postgresql_nulls_not_distinct=True
        ),
        CheckConstraint("posting_count <= total_postings", name="count_le_total"),
        Index(None, "skill_id", "month"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"))
    month: Mapped[date] = mapped_column(Date)  # first day of month
    skill_id: Mapped[int] = mapped_column(ForeignKey("skills.id", ondelete="CASCADE"))
    role_id: Mapped[int | None] = mapped_column(ForeignKey("job_roles.id"))
    posting_count: Mapped[int] = mapped_column(BigInteger)
    total_postings: Mapped[int] = mapped_column(BigInteger)
    # Denominator restricted to postings that list at least one recognised skill.
    # For sources whose provider sometimes omits skills, shares against this are
    # not distorted by changes in how often skills are listed.
    total_postings_with_skills: Mapped[int | None] = mapped_column(BigInteger)
    computed_at: Mapped[datetime] = _created_at()


# --------------------------------------------------------------------------- forecasting


class ForecastRun(Base):
    __tablename__ = "forecast_runs"
    __table_args__ = (Index(None, "skill_id", "source_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"))
    skill_id: Mapped[int] = mapped_column(ForeignKey("skills.id", ondelete="CASCADE"))
    model_name: Mapped[str] = mapped_column(String(50))
    params: Mapped[dict[str, Any] | None]
    train_start: Mapped[date] = mapped_column(Date)
    train_end: Mapped[date] = mapped_column(Date)
    test_start: Mapped[date | None] = mapped_column(Date)
    test_end: Mapped[date | None] = mapped_column(Date)
    mae: Mapped[float | None] = mapped_column(Float)
    rmse: Mapped[float | None] = mapped_column(Float)
    mape: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = _created_at()

    points: Mapped[list[ForecastPoint]] = relationship(cascade="all, delete-orphan")


class ForecastPoint(Base):
    __tablename__ = "forecast_points"
    __table_args__ = (UniqueConstraint("run_id", "period", "is_backtest"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("forecast_runs.id", ondelete="CASCADE"))
    period: Mapped[date] = mapped_column(Date)
    is_backtest: Mapped[bool] = mapped_column(Boolean)
    actual: Mapped[float | None] = mapped_column(Float)
    predicted: Mapped[float] = mapped_column(Float)
    lower: Mapped[float | None] = mapped_column(Float)
    upper: Mapped[float | None] = mapped_column(Float)


# --------------------------------------------------------------------------- users' analyses


class ResumeSession(Base):
    """Derived results of a resume analysis. The resume file and its text are
    never stored."""

    __tablename__ = "resume_sessions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    target_role: Mapped[str | None] = mapped_column(String(300))
    extracted_skills: Mapped[list[Any] | None]
    readiness: Mapped[dict[str, Any] | None]
    created_at: Mapped[datetime] = _created_at()


class RecommendationResult(Base):
    __tablename__ = "recommendation_results"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    resume_session_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("resume_sessions.id", ondelete="SET NULL")
    )
    input_skills: Mapped[list[Any]]
    results: Mapped[dict[str, Any]]
    created_at: Mapped[datetime] = _created_at()


# --------------------------------------------------------------------------- retrieval


class RagPassage(Base):
    """A retrievable unit of text (a chunk of a job document) with metadata.

    Vectors live in the FAISS index (keyed by this id); ``embedded_at`` and
    ``embedding_model`` record which passages have been embedded, so embedding
    is resumable and incremental.
    """

    __tablename__ = "rag_passages"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index"),
        Index(None, "source_id"),
        Index(None, "embedded_at", postgresql_where="embedded_at IS NULL"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("job_documents.id", ondelete="CASCADE"))
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"))
    chunk_index: Mapped[int] = mapped_column(SmallInteger)
    text: Mapped[str] = mapped_column(Text)
    # Keyword-search text: lemmatised, stop words removed (TextCleaner).
    text_clean: Mapped[str | None] = mapped_column(Text)
    metadata_: Mapped[dict[str, Any] | None] = mapped_column("metadata", JSONB)
    embedding_model: Mapped[str | None] = mapped_column(String(200))
    embedded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _created_at()
