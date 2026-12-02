"""Phase 5: passages, resumable embedding, FAISS and BM25 indexes.

A deterministic hashing encoder stands in for the sentence transformer so the
tests are fast and need no model download.
"""

import hashlib

import numpy as np
import psycopg
import pytest

from backend.embeddings.passages import chunk_text
from backend.vector_store.bm25_store import BM25Store
from backend.vector_store.faiss_store import FaissStore
from tests.conftest import requires_db
from tests.test_ingestion import db, jobs_row, kaggle_row, write_csv  # noqa: F401  (fixture)

DIM = 64


def fake_encoder(texts):
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for tok in t.lower().replace(",", " ").replace(".", " ").split():
            out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


# ---------------------------------------------------------------------------- chunking


def test_chunk_text_packs_sentences_and_labels_sections():
    chunks = chunk_text([("Skills", "Python. SQL."), ("Description", "Builds pipelines. Owns ETL.")], max_words=4)
    assert chunks[0].startswith("Skills: Python.")
    assert any(c.startswith("Description: Builds pipelines.") for c in chunks)
    assert all(len(c.split()) <= 4 or "." not in c[:-1] for c in chunks)


def test_long_sentence_is_kept_whole():
    long = " ".join(["word"] * 50) + "."
    assert chunk_text([("D", long)], max_words=10) == [f"D: {long}"]


# ---------------------------------------------------------------------------- indexes (pure)


def test_faiss_search_and_filtering(tmp_path):
    texts = ["python sql data pipelines", "react css frontend", "kubernetes docker devops", "python pandas"]
    ids = np.array([10, 20, 30, 40])
    store = FaissStore.build(ids, fake_encoder(texts), "fake")
    store.save(tmp_path)
    store = FaissStore.load(tmp_path)
    q = fake_encoder(["python"])
    assert {h.passage_id for h in store.search(q, k=2)} == {10, 40}
    hits = store.search(q, k=2, allowed_ids=np.array([20, 40]))
    assert hits[0].passage_id == 40 and {h.passage_id for h in hits} <= {20, 40}
    assert store.search(q, k=3, allowed_ids=np.array([], dtype=np.int64)) == []


def test_bm25_ranks_by_term_rarity_and_respects_filter(tmp_path):
    cleaned = ["python sql", "python spark kafka", "python", "react css"]
    store = BM25Store.build(np.array([1, 2, 3, 4]), cleaned)
    store.save(tmp_path)
    store = BM25Store.load(tmp_path)
    hits = store.search("Kafka and Python")
    assert hits[0].passage_id == 2  # rare term 'kafka' dominates
    assert 4 not in {h.passage_id for h in hits}  # no shared terms, no hit
    assert [h.passage_id for h in store.search("python", allowed_ids=np.array([3]))] == [3]
    assert store.search("gardening") == []


# ---------------------------------------------------------------------------- database pipeline


@pytest.fixture
def loaded(db, tmp_path):  # noqa: F811
    from backend.ingestion.extraction import extract_pending
    from backend.ingestion.pipeline import ingest_file
    from backend.ingestion.taxonomy_sync import sync_taxonomy

    ingest_file("kaggle_job_descriptions", write_csv(tmp_path / "k.csv", [kaggle_row(str(i)) for i in range(3)]))
    ingest_file("lukebarousse_data_jobs", write_csv(tmp_path / "j.csv", [
        jobs_row(skills="['python', 'sql']"), jobs_row(skills="['python', 'sql']", company_name="B"),
        jobs_row(title="Data Scientist", skills="['python', 'pytorch']", company_name="C")]))
    sync_taxonomy()
    extract_pending()
    return db


@requires_db
def test_passages_are_built_once_with_metadata(loaded):
    from backend.embeddings.passages import build_passages

    assert build_passages()["passages"] == 3  # 1 Kaggle text + 2 distinct skill lists
    assert build_passages().get("passages", 0) == 0  # incremental: nothing new
    rows = loaded.execute(
        "SELECT text, metadata FROM rag_passages ORDER BY id").fetchall()
    kaggle_text, kaggle_meta = rows[0]
    assert kaggle_text.startswith("Role: Data Engineer.") and "Responsibilities:" in kaggle_text
    assert kaggle_meta["posting_count"] == 3 and kaggle_meta["source"] == "kaggle_job_descriptions"
    jobs = {r[0] for r in rows[1:]}
    assert any("Skills required: Python, SQL." in t and "Senior Data Engineer" in t for t in jobs)


@requires_db
def test_embedding_is_resumable_and_index_matches_database(loaded):
    from backend.config import get_settings
    from backend.embeddings.generator import embed_pending, load_shards
    from backend.embeddings.indexing import build_indexes, status
    from backend.embeddings.passages import build_passages

    model = get_settings().embedding_model
    build_passages()
    first = embed_pending(model, encoder=fake_encoder, batch_size=2, max_batches=1)
    assert first["embedded"] == 2 and status()["pending"] == 1  # "crash" after one batch
    second = embed_pending(model, encoder=fake_encoder, batch_size=2)
    assert second["embedded"] == 1 and status()["pending"] == 0  # resumed, nothing repeated
    ids, vecs = load_shards(model)
    assert len(ids) == 3 and vecs.shape == (3, DIM)

    res = build_indexes()
    assert res["faiss_vectors"] == 3 and res["bm25_documents"] == 3

    # A passage deleted after embedding must not stay in the vector index.
    loaded.execute("DELETE FROM rag_passages WHERE id = (SELECT max(id) FROM rag_passages)")
    loaded.commit()
    res = build_indexes()
    assert res["faiss_vectors"] == 2 and res["stale_vectors_dropped"] == 1
