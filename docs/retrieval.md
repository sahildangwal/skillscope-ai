# Retrieval infrastructure: passages, embeddings, vector and keyword indexes

Code: `backend/embeddings/`, `backend/vector_store/` · CLI: `python -m backend.embeddings.indexing {passages|embed|index|all|status}`

## Passages: what is retrievable

| Source | Passage | Count |
|---|---|---|
| Original Kaggle dataset | Each distinct role text (skills + description + responsibilities), split into sentence-packed chunks of at most 160 words. Each chunk starts with a contextual header, `Role: <role>.`, so it is self-explanatory when retrieved alone. All 376 texts fit in one chunk (average 70 words). | 376 |
| data_jobs (real) | One passage per distinct skill list: the roles using it (with posting counts), up to three of the most common real job titles, and the canonical skills. | 177,563 |

Postings are **not** embedded one by one. The 2.4M postings share 177,939 distinct texts, so per-posting vectors would
mostly duplicate each other. Posting-level evidence (job title, company, date, country) is fetched with SQL for the
retrieved passages at answer time. Each passage stores metadata (source, roles, titles, posting count, date range,
skills) for filtering and display.

## Embeddings

* Model: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, normalised), configurable via
  `SKILLSCOPE_EMBEDDING_MODEL`. The same model is used for queries.
* Batches of 2,048 passages are written as shard files (`ids` + float16 vectors, written atomically) under
  `data/embeddings/<model>/shards/`. Each passage is marked `embedded_at` / `embedding_model` only after its shard is
  on disk.
* **Resumable and incremental.** An interruption loses at most one batch. Re-running embeds only passages that are
  pending, or that were embedded with a different model.

## Indexes

| Index | Implementation | Why |
|---|---|---|
| Vector | FAISS `IndexIDMap2(IndexFlatIP)`, i.e. exact cosine similarity, keyed by passage id | At ~1.8·10⁵ × 384 exact search takes milliseconds with no approximation error. The same interface can wrap IVF/HNSW for much larger corpora. |
| Keyword | Okapi BM25 (k1 = 1.5, b = 0.75) as a precomputed sparse weight matrix (SciPy) | A query is one sparse column sum, so there is no Python loop over documents. Cleaned text means "pipelines" matches "pipeline"; tokens keep c++, c#, node.js. |

* **Filtered search.** Metadata filters (source, role, date, country) are resolved to passage ids with SQL. FAISS
  then searches *within* that set (`IDSelectorBatch`) and BM25 masks to it. The top-k is the best within the filter,
  not a post-filtered global top-k.
* **Consistency.** When an index is rebuilt, the stored vectors are checked against the database. Vectors of deleted
  passages are dropped. Passages marked embedded but missing a vector raise an error instead of being silently
  absent.
* Index builds write a `manifest.json` (model, dimensions, count, build time).
