"""nl2sql read-only query surface

Revision ID: fbb5881cdf97
Revises: cceb15db9d73
Create Date: 2026-12-02 10:08:41.655120

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'fbb5881cdf97'
down_revision: Union[str, Sequence[str], None] = 'cceb15db9d73'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


VIEWS = {
    # One row per job posting. dataset: 'real' (data_jobs, 2023) or 'original_synthetic' (Kaggle).
    "postings": """
        SELECT p.id AS posting_id,
               CASE s.key WHEN 'lukebarousse_data_jobs' THEN 'real' ELSE 'original_synthetic' END AS dataset,
               r.name AS role, p.job_title, p.company, p.country, p.work_type,
               p.posted_date, date_trunc('month', p.posted_date)::date AS posted_month,
               extract(year FROM p.posted_date)::int AS posted_year,
               p.is_it_original AS in_original_it_subset,
               EXISTS (SELECT 1 FROM public.document_skill_set x WHERE x.document_id = p.document_id) AS lists_skills
        FROM public.job_postings p
        JOIN public.data_sources s ON s.id = p.source_id
        LEFT JOIN public.job_roles r ON r.id = p.role_id""",
    # One row per (posting, skill): a skill counted once per posting.
    "posting_skills": """
        SELECT p.id AS posting_id,
               CASE s.key WHEN 'lukebarousse_data_jobs' THEN 'real' ELSE 'original_synthetic' END AS dataset,
               r.name AS role, sk.canonical_name AS skill, c.name AS category,
               p.posted_date, date_trunc('month', p.posted_date)::date AS posted_month,
               extract(year FROM p.posted_date)::int AS posted_year,
               p.country, p.is_it_original AS in_original_it_subset
        FROM public.job_postings p
        JOIN public.data_sources s ON s.id = p.source_id
        LEFT JOIN public.job_roles r ON r.id = p.role_id
        JOIN public.document_skill_set ds ON ds.document_id = p.document_id
        JOIN public.skills sk ON sk.id = ds.skill_id
        LEFT JOIN public.skill_categories c ON c.id = sk.category_id""",
    "skills": """
        SELECT sk.canonical_name AS skill, c.name AS category, sk.description
        FROM public.skills sk LEFT JOIN public.skill_categories c ON c.id = sk.category_id""",
    # Precomputed monthly counts; role NULL = all roles of the dataset.
    "monthly_skill_stats": """
        SELECT CASE s.key WHEN 'lukebarousse_data_jobs' THEN 'real' ELSE 'original_synthetic' END AS dataset,
               m.month, r.name AS role, sk.canonical_name AS skill, m.posting_count AS postings,
               m.total_postings, m.total_postings_with_skills,
               round(m.posting_count::numeric / nullif(m.total_postings_with_skills, 0), 4)
                 AS share_of_postings_listing_skills
        FROM public.monthly_skill_stats m
        JOIN public.data_sources s ON s.id = m.source_id
        JOIN public.skills sk ON sk.id = m.skill_id
        LEFT JOIN public.job_roles r ON r.id = m.role_id""",
    # Precomputed yearly / all-time counts per skill (role NULL = all roles). Fast: built from the
    # monthly table, so prefer these for "share of postings" questions.
    "yearly_skill_stats": """
        WITH t AS (
            SELECT source_id, role_id, extract(year FROM month)::int AS year,
                   sum(total_postings) AS total_postings, sum(total_postings_with_skills) AS total_postings_with_skills
            FROM (SELECT DISTINCT source_id, role_id, month, total_postings, total_postings_with_skills
                  FROM public.monthly_skill_stats) d
            GROUP BY 1, 2, 3)
        SELECT CASE s.key WHEN 'lukebarousse_data_jobs' THEN 'real' ELSE 'original_synthetic' END AS dataset,
               t.year, r.name AS role, sk.canonical_name AS skill, c.name AS category,
               sum(m.posting_count) AS postings, t.total_postings, t.total_postings_with_skills,
               round(sum(m.posting_count)::numeric / nullif(t.total_postings_with_skills, 0), 4)
                 AS share_of_postings_listing_skills
        FROM public.monthly_skill_stats m
        JOIN t ON t.source_id = m.source_id AND t.role_id IS NOT DISTINCT FROM m.role_id
              AND t.year = extract(year FROM m.month)::int
        JOIN public.data_sources s ON s.id = m.source_id
        JOIN public.skills sk ON sk.id = m.skill_id
        LEFT JOIN public.skill_categories c ON c.id = sk.category_id
        LEFT JOIN public.job_roles r ON r.id = m.role_id
        GROUP BY s.key, t.year, r.name, sk.canonical_name, c.name, t.total_postings, t.total_postings_with_skills""",
    "skill_stats": """
        WITH t AS (
            SELECT source_id, role_id, sum(total_postings) AS total_postings,
                   sum(total_postings_with_skills) AS total_postings_with_skills
            FROM (SELECT DISTINCT source_id, role_id, month, total_postings, total_postings_with_skills
                  FROM public.monthly_skill_stats) d
            GROUP BY 1, 2)
        SELECT CASE s.key WHEN 'lukebarousse_data_jobs' THEN 'real' ELSE 'original_synthetic' END AS dataset,
               r.name AS role, sk.canonical_name AS skill, c.name AS category,
               sum(m.posting_count) AS postings, t.total_postings, t.total_postings_with_skills,
               round(sum(m.posting_count)::numeric / nullif(t.total_postings_with_skills, 0), 4)
                 AS share_of_postings_listing_skills
        FROM public.monthly_skill_stats m
        JOIN t ON t.source_id = m.source_id AND t.role_id IS NOT DISTINCT FROM m.role_id
        JOIN public.data_sources s ON s.id = m.source_id
        JOIN public.skills sk ON sk.id = m.skill_id
        LEFT JOIN public.skill_categories c ON c.id = sk.category_id
        LEFT JOIN public.job_roles r ON r.id = m.role_id
        GROUP BY s.key, r.name, sk.canonical_name, c.name, t.total_postings, t.total_postings_with_skills""",
    "skill_pairs": """
        SELECT CASE s.key WHEN 'lukebarousse_data_jobs' THEN 'real' ELSE 'original_synthetic' END AS dataset,
               a.canonical_name AS skill_a, b.canonical_name AS skill_b, c.posting_count AS postings
        FROM public.skill_cooccurrences c
        JOIN public.data_sources s ON s.id = c.source_id
        JOIN public.skills a ON a.id = c.skill_a_id
        JOIN public.skills b ON b.id = c.skill_b_id""",
}


def _readonly_role() -> str | None:
    """The NL2SQL role is the user of SKILLSCOPE_READONLY_DATABASE_URL."""
    from sqlalchemy.engine import make_url

    from backend.config import get_settings

    try:
        return make_url(get_settings().readonly_database_url.get_secret_value()).username
    except Exception:
        return None


def upgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS nl2sql")
    for name, sql in VIEWS.items():
        op.execute(f"CREATE OR REPLACE VIEW nl2sql.{name} AS {sql}")
    role = _readonly_role()
    if not role:
        return
    bind = op.get_bind()
    exists = bind.execute(sa.text("SELECT 1 FROM pg_roles WHERE rolname = :r"), {"r": role}).scalar()
    current = bind.execute(sa.text("SELECT current_user")).scalar()
    if not exists or role == current:
        return  # e.g. a single-user setup: nothing to restrict
    q = sa.sql.quoted_name(role, quote=True)
    # The read-only role sees ONLY the nl2sql views (views run with their owner's rights,
    # so no grant on the underlying tables is needed or given).
    op.execute(f'REVOKE ALL ON ALL TABLES IN SCHEMA public FROM "{q}"')
    op.execute(f'REVOKE CREATE ON SCHEMA public FROM "{q}"')
    op.execute(f'GRANT USAGE ON SCHEMA nl2sql TO "{q}"')
    op.execute(f'GRANT SELECT ON ALL TABLES IN SCHEMA nl2sql TO "{q}"')


def downgrade() -> None:
    op.execute("DROP SCHEMA IF EXISTS nl2sql CASCADE")
