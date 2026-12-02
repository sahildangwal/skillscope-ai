"""NLP stage: clean text and extract skills for documents not yet processed.

* ``text`` documents (descriptions, skills prose, responsibilities) go through
  the TextCleaner and the HybridSkillExtractor (rules + context).
* ``token_list`` documents (skills already extracted by the data provider) are
  normalised through the taxonomy and stored with method ``source``.

Work is committed per batch together with ``extracted_at``, so the stage is
resumable and only ever processes new documents.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter

import psycopg

from backend.database.connection import psycopg_dsn
from backend.nlp.skill_extractor import HybridSkillExtractor
from backend.nlp.skill_taxonomy import get_taxonomy
from backend.preprocessing.cleaner import TextCleaner

logger = logging.getLogger(__name__)

BATCH_SIZE = 2_000
FIELDS = (("skills", "skills_raw"), ("description", "description_raw"),
          ("responsibilities", "responsibilities_raw"))


def extract_pending(reset: bool = False, batch_size: int = BATCH_SIZE) -> dict:
    tax = get_taxonomy()
    extractor = HybridSkillExtractor(tax)  # semantic layer off: see docs/nlp.md
    cleaner = TextCleaner()
    stats: Counter = Counter()
    unmapped: Counter = Counter()
    started = time.monotonic()

    with psycopg.connect(psycopg_dsn()) as conn:
        skill_ids = dict(conn.execute("SELECT canonical_name, id FROM skills").fetchall())
        missing = set(tax.skills) - set(skill_ids)
        if missing:
            raise RuntimeError(f"taxonomy not synced to the database ({len(missing)} skills missing)")
        if reset:
            conn.execute("DELETE FROM document_skills WHERE method IN ('rule', 'context', 'semantic', 'source')")
            conn.execute("UPDATE job_documents SET extracted_at = NULL")
            conn.commit()
        last_id = 0
        while True:
            batch = conn.execute(
                """SELECT id, skills_format, description_raw, skills_raw, responsibilities_raw
                   FROM job_documents WHERE extracted_at IS NULL AND id > %s ORDER BY id LIMIT %s""",
                (last_id, batch_size),
            ).fetchall()
            if not batch:
                break
            last_id = batch[-1][0]
            skill_rows, doc_updates = [], []
            text_docs = [b for b in batch if b[1] == "text"]
            token_docs = [b for b in batch if b[1] == "token_list"]

            if text_docs:
                cleaned = {
                    col: list(cleaner.clean_many(d[idx] for d in text_docs))
                    for col, idx in (("description", 2), ("skills", 3), ("responsibilities", 4))
                }
                for i, (doc_id, _, desc, skills, resp) in enumerate(text_docs):
                    matches = extractor.extract_fields(
                        {"skills": skills, "description": desc, "responsibilities": resp})
                    best: dict[tuple[str, str], object] = {}
                    for m in matches:
                        k = (m.skill, m.method)
                        if k not in best or m.confidence > best[k].confidence:
                            best[k] = m
                    for (skill, method), m in best.items():
                        skill_rows.append((doc_id, skill_ids[skill], method, m.confidence, m.field, m.text))
                    doc_updates.append((cleaned["description"][i], cleaned["skills"][i],
                                        cleaned["responsibilities"][i], doc_id))
                    stats["text_documents"] += 1

            for doc_id, _, _, skills_json, _ in token_docs:
                tokens = json.loads(skills_json) if skills_json else []
                seen = set()
                for tok in tokens:
                    name = tax.normalize_token(tok)
                    if name is None:
                        unmapped[tok] += 1
                        continue
                    if name not in seen:
                        seen.add(name)
                        skill_rows.append((doc_id, skill_ids[name], "source", 1.0, "skills", tok))
                doc_updates.append((None, " ".join(tokens) or None, None, doc_id))
                stats["token_list_documents"] += 1

            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO document_skills (document_id, skill_id, method, confidence, field, evidence)
                       VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
                    skill_rows,
                )
                cur.executemany(
                    """UPDATE job_documents SET description_clean = %s, skills_clean = %s,
                           responsibilities_clean = %s, cleaned_at = now(), extracted_at = now()
                       WHERE id = %s""",
                    doc_updates,
                )
            conn.commit()
            stats["skill_rows"] += len(skill_rows)
            logger.info("  extracted %s documents (%s skill rows) %.0fs",
                        stats["text_documents"] + stats["token_list_documents"], stats["skill_rows"],
                        time.monotonic() - started)

    stats["unmapped_tokens"] = dict(unmapped.most_common(20))
    stats["elapsed_seconds"] = round(time.monotonic() - started, 1)
    return dict(stats)
