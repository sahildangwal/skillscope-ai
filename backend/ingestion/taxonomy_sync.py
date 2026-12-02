"""Synchronise the YAML taxonomy into the skill_categories / skills / skill_aliases tables.

Idempotent upserts. Skills removed from the YAML are not deleted (extracted
rows may reference them); they are reported so they can be reviewed.
"""

from __future__ import annotations

import logging

import psycopg

from backend.database.connection import psycopg_dsn
from backend.nlp.skill_taxonomy import Taxonomy, get_taxonomy

logger = logging.getLogger(__name__)


def sync_taxonomy(taxonomy: Taxonomy | None = None) -> dict:
    tax = taxonomy or get_taxonomy()
    with psycopg.connect(psycopg_dsn()) as conn, conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO skill_categories (name) VALUES (%s) ON CONFLICT (name) DO NOTHING""",
            [(c,) for c in tax.categories.values()],
        )
        cats = dict(cur.execute("SELECT name, id FROM skill_categories").fetchall())
        cur.executemany(
            """INSERT INTO skills (canonical_name, category_id, description, taxonomy_source)
               VALUES (%s, %s, %s, 'curated')
               ON CONFLICT (canonical_name) DO UPDATE
               SET category_id = EXCLUDED.category_id, description = EXCLUDED.description""",
            [(e.name, cats[e.category], e.description) for e in tax.skills.values()],
        )
        ids = dict(cur.execute("SELECT canonical_name, id FROM skills").fetchall())
        alias_rows = {
            (a, ids[e.name])
            for e in tax.skills.values()
            for a in set(e.aliases) | set(e.tokens) | {x.lower() for x in e.ambiguous + e.case_sensitive}
        }
        cur.execute("DELETE FROM skill_aliases")
        cur.executemany("INSERT INTO skill_aliases (alias, skill_id) VALUES (%s, %s)", sorted(alias_rows))
        orphans = sorted(set(ids) - set(tax.skills))
        conn.commit()
    if orphans:
        logger.warning("Skills in the database but no longer in the taxonomy: %s", orphans)
    return {"categories": len(tax.categories), "skills": len(tax.skills),
            "aliases": len(alias_rows), "orphaned_skills": orphans}
