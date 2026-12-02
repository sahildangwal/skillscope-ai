"""Build retrieval passages from job documents.

* ``text`` documents (original dataset): skills, description and responsibilities
  are split into sentence-packed chunks of at most ``MAX_WORDS`` words. Each chunk
  gets a contextual header naming the role, so a chunk is self-explanatory when
  retrieved on its own.
* ``token_list`` documents (data_jobs): a compact passage with the role(s),
  the most common real job titles using this skill set, and the canonical skills.

Metadata (source, roles, titles, posting count, date range, skills) is stored
with every passage for filtering and for showing evidence. Only documents that
have no passages yet are processed, unless ``rebuild=True``.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter, defaultdict

import psycopg

from backend.database.connection import psycopg_dsn
from backend.preprocessing.cleaner import TextCleaner

logger = logging.getLogger(__name__)

MAX_WORDS = 160
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
DOC_BATCH = 5_000


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text or "") if s.strip()]


def chunk_text(sections: list[tuple[str, str]], max_words: int = MAX_WORDS) -> list[str]:
    """Greedy sentence packing across labelled sections ("Skills: ...").

    Sentences are never split; a single sentence longer than ``max_words``
    becomes its own chunk.
    """
    units: list[str] = []
    for label, body in sections:
        for i, sent in enumerate(split_sentences(body)):
            units.append(f"{label}: {sent}" if i == 0 else sent)
    chunks, current, words = [], [], 0
    for u in units:
        n = len(u.split())
        if current and words + n > max_words:
            chunks.append(" ".join(current))
            current, words = [], 0
        current.append(u)
        words += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def _fmt_roles(roles: Counter) -> str:
    if len(roles) == 1:
        return next(iter(roles))
    return ", ".join(f"{r} ({n:,})" for r, n in roles.most_common(4))


def build_passages(rebuild: bool = False, doc_batch: int = DOC_BATCH) -> dict:
    cleaner = TextCleaner()
    stats: Counter = Counter()
    t0 = time.monotonic()
    with psycopg.connect(psycopg_dsn()) as conn:
        if rebuild:
            conn.execute("DELETE FROM rag_passages")
            conn.commit()
        last_id = 0
        while True:
            docs = conn.execute(
                """SELECT d.id, d.skills_format, d.description_raw, d.skills_raw, d.responsibilities_raw
                   FROM job_documents d
                   WHERE d.id > %s AND d.extracted_at IS NOT NULL
                     AND NOT EXISTS (SELECT 1 FROM rag_passages rp WHERE rp.document_id = d.id)
                   ORDER BY d.id LIMIT %s""",
                (last_id, doc_batch),
            ).fetchall()
            if not docs:
                break
            last_id = docs[-1][0]
            ids = [d[0] for d in docs]
            meta = _document_metadata(conn, ids)
            rows = []
            for doc_id, fmt, desc, skills_raw, resp in docs:
                m = meta.get(doc_id)
                if m is None:  # document no longer referenced by any posting
                    continue
                roles = Counter(m["roles"])
                header = f"Role: {_fmt_roles(roles)}."
                if fmt == "text":
                    chunks = chunk_text([("Skills", skills_raw or ""), ("Description", desc or ""),
                                         ("Responsibilities", resp or "")])
                    texts = [f"{header} {c}" for c in chunks]
                else:
                    titles = "; ".join(m["titles"])
                    skills = ", ".join(m["skills"]) or "none listed"
                    texts = [f"{header} Example job titles: {titles}. Skills required: {skills}."]
                for i, t in enumerate(texts):
                    rows.append([doc_id, m["source_id"], i, t, json.dumps(m)])
            cleaned = cleaner.clean_many(r[3] for r in rows)
            for r, c in zip(rows, cleaned):
                r.insert(4, c)
            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO rag_passages (document_id, source_id, chunk_index, text, text_clean, metadata)
                       VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (document_id, chunk_index) DO NOTHING""",
                    rows,
                )
            conn.commit()
            stats["documents"] += len(docs)
            stats["passages"] += len(rows)
            logger.info("  passages: %s documents -> %s passages (%.0fs)", f"{stats['documents']:,}",
                        f"{stats['passages']:,}", time.monotonic() - t0)
    stats["seconds"] = round(time.monotonic() - t0, 1)
    return dict(stats)


def _document_metadata(conn: psycopg.Connection, doc_ids: list[int]) -> dict[int, dict]:
    out: dict[int, dict] = {}
    roles: dict[int, Counter] = defaultdict(Counter)
    for doc_id, source_id, source_key, role, n, dmin, dmax, it in conn.execute(
        """SELECT p.document_id, p.source_id, s.key, r.name, count(*), min(p.posted_date),
                  max(p.posted_date), bool_or(p.is_it_original)
           FROM job_postings p JOIN data_sources s ON s.id = p.source_id
           LEFT JOIN job_roles r ON r.id = p.role_id
           WHERE p.document_id = ANY(%s)
           GROUP BY p.document_id, p.source_id, s.key, r.name""",
        (doc_ids,),
    ):
        m = out.setdefault(doc_id, {"source_id": source_id, "source": source_key, "posting_count": 0,
                                    "date_min": None, "date_max": None, "is_it_original": False})
        roles[doc_id][role or "Unknown"] += n
        m["posting_count"] += n
        m["date_min"] = min(filter(None, [m["date_min"], str(dmin) if dmin else None]), default=None)
        m["date_max"] = max(filter(None, [m["date_max"], str(dmax) if dmax else None]), default=None)
        m["is_it_original"] = m["is_it_original"] or bool(it)
    titles: dict[int, Counter] = defaultdict(Counter)
    for doc_id, title, n in conn.execute(
        """SELECT document_id, job_title, count(*) FROM job_postings
           WHERE document_id = ANY(%s) AND job_title IS NOT NULL GROUP BY 1, 2""",
        (doc_ids,),
    ):
        titles[doc_id][title] += n
    skills: dict[int, list[str]] = defaultdict(list)
    for doc_id, name in conn.execute(
        """SELECT DISTINCT ds.document_id, s.canonical_name FROM document_skills ds
           JOIN skills s ON s.id = ds.skill_id WHERE ds.document_id = ANY(%s)
           ORDER BY 1, 2""",
        (doc_ids,),
    ):
        skills[doc_id].append(name)
    for doc_id, m in out.items():
        m["roles"] = dict(roles[doc_id].most_common())
        m["titles"] = [t for t, _ in titles[doc_id].most_common(3)]
        m["skills"] = skills[doc_id]
    return out
