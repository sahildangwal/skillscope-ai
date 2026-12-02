# Running SkillScope AI with Docker (Phase 14)

Three containers, started by `docker-compose.yml`:

```
           browser
              │  :8501
   ┌──────────▼──────────┐   HTTP    ┌─────────────────────┐   SQL    ┌──────────────────┐
   │ frontend (Streamlit)├──────────►│ api (FastAPI)       ├─────────►│ db (PostgreSQL 16)│
   │ calls the API only  │  :8000    │ migrations on start │          │ volume: pgdata    │
   └─────────────────────┘           │ volume: ./data      │          └──────────────────┘
                                     └─────────────────────┘
```

* **One image** (`skillscope-ai:latest`) serves both the API and the dashboard; the command (`api` or
  `frontend`) decides which. Any other command runs as-is, which is how the data pipeline is run.
* **CPU-only.** PyTorch is installed from its CPU index (the default wheel adds about 4 GB of CUDA libraries).
  The spaCy model, NLTK stop words and the two transformer models (embeddings, reranker) are baked into the
  image, so containers start without downloads. Image size: about 3.9 GB, mostly the ML libraries.
* **Least privilege.** Containers run as an unprivileged user. NL2SQL queries use a separate database role
  that can only `SELECT` from the `nl2sql` views (created by `docker/postgres/init-roles.sh`, granted by the
  migrations).
* **No credentials in files under version control.** Passwords and API keys come from `.env`, which is
  git-ignored and excluded from the image by `.dockerignore`. Compose refuses to start without the two
  database passwords.

## Quick start

```bash
cp .env.example .env
# edit .env: set POSTGRES_PASSWORD and SKILLSCOPE_READONLY_PASSWORD
# optional: SKILLSCOPE_LLM_PROVIDER=groq, SKILLSCOPE_LLM_MODEL=openai/gpt-oss-120b, GROQ_API_KEY=...
docker compose up -d --build
```

The API applies database migrations when it starts. Open http://localhost:8501 (dashboard) and
http://localhost:8000/docs (API). The pages work but show no data until the pipeline has run.

## Load the data (once)

Put the datasets in `data/raw/` (see `data/raw/README.md`), then:

```bash
docker compose run --rm api python -m backend.ingestion.pipeline all    # load, extract skills, aggregate
docker compose run --rm api python -m backend.embeddings.indexing all   # passages, embeddings, FAISS + BM25
docker compose restart api                                              # pick up the new indexes
```

On a 4-core machine the full pipeline takes roughly 10 minutes and the index build 15–20 minutes. To try
the stack quickly, load a subset first, for example:

```bash
docker compose run --rm api python -m backend.ingestion.pipeline ingest \
    --source lukebarousse_data_jobs --file /app/data/raw/lukebarousse_data_jobs/data_jobs.csv --limit 50000
docker compose run --rm api python -m backend.ingestion.pipeline extract
docker compose run --rm api python -m backend.ingestion.pipeline aggregate
docker compose run --rm api python -m backend.embeddings.indexing all
```

Evaluation scripts run the same way, e.g.
`docker compose run --rm api python -m backend.evaluation.retrieval_eval`.

## Configuration

| Variable (in `.env`) | Default | Purpose |
|---|---|---|
| `POSTGRES_PASSWORD` | required | password of the main database role |
| `SKILLSCOPE_READONLY_PASSWORD` | required | password of the read-only NL2SQL role |
| `POSTGRES_USER`, `POSTGRES_DB`, `SKILLSCOPE_READONLY_USER` | `skillscope`, `skillscope`, `skillscope_readonly` | names |
| `API_PORT`, `FRONTEND_PORT` | `8000`, `8501` | published ports |
| `SKILLSCOPE_LLM_PROVIDER` and keys | `none` | LLM mode; without one the app runs fully in local mode |
| `SKILLSCOPE_TORCH_THREADS` | half the cores | CPU threads for the embedding and reranker models |
| `API_WORKERS` | `1` | Uvicorn worker processes (each loads its own models, about 1 GB of memory) |

Compose builds both database URLs itself (host `db`), so the `SKILLSCOPE_DATABASE_URL` values in `.env`
are only used when running outside Docker.

## Building behind a proxy

If your network uses a TLS-intercepting proxy, pass it as a build argument and its CA certificate as a build
secret. The certificate is used only during the build and is not stored in the image:

```bash
docker build --secret id=extra_ca,src=/path/to/proxy-ca.crt \
             --build-arg HTTPS_PROXY=http://proxy.example:3128 -t skillscope-ai:latest .
```

## Operations

```bash
docker compose ps                          # status and health
docker compose logs -f api                 # API logs (resume contents are never logged)
docker compose down                        # stop (data is kept in the pgdata volume and ./data)
docker compose down -v                     # stop and delete the database volume
```

Health checks: the API at `/api/health` (also reports database status and schema revision), the dashboard at
`/_stcore/health`; the dashboard starts only once the API is healthy.

## How this was tested

The image was built and the stack started with these files, unchanged, on Docker 29 (the build used the
proxy options above, because the test machine sits behind one). Verified:

* migrations ran on first start; the API and dashboard health checks passed;
* the read-only role can `SELECT` from the `nl2sql` views and cannot read the base tables;
* containers run as the unprivileged `app` user;
* the pipeline ran inside the containers on 50,000 real postings (ingestion, extraction, aggregation and
  the index build of 24,892 passages) in 6.4 minutes;
* against that data: analytics, hybrid search (0.15 s), the assistant in local mode (0.9 s, and it declined an
  out-of-scope occupation), NL2SQL with the rule generator (and declining a write request), the knowledge
  graph, recommendations (0.6 s), resume analysis of a test PDF and a forecast (13 s, seven models
  backtested) all answered; the Overview, Assistant, Career and Evaluation pages rendered without errors.

The test found one problem, now fixed: with the models baked in, the Hugging Face client still tried the
network on every model load and, with none available, retried for about 30 s. The image now sets
`HF_HUB_OFFLINE=1` whenever the models are baked (`BAKE_MODELS=1`, the default).

Not tested: the full 2.4 M-posting load inside Docker (it is the same code as the local pipeline, which was
run on the full data), and deployment to a cloud host.
