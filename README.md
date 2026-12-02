# SkillScope AI

**Intelligent Technology Job Market & Career Intelligence Platform.** This evolves the final-year project
[*Evolution of Tech Job Skills Using Job Postings Big Data*](https://github.com/sahildangwal/evolution-of-tech-job-skills-using-job-postings-big-data)
into an AI platform: a data pipeline, hybrid NLP skill extraction, RAG, NL2SQL, forecasting, a knowledge graph,
resume analysis and career recommendations.

> **Status:** all 14 phases are implemented and tested. Measured quality, limitations and how each number
> was obtained are in [docs/evaluation](docs/evaluation/README.md).

| Phase | Scope | Status |
|---|---|---|
| 1 | Audit of the original project ([docs/audit.md](docs/audit.md)) | ✅ |
| 2 | Foundation: structure, config, PostgreSQL schema and migrations, FastAPI skeleton, tests | ✅ |
| 3 | NLP: skill taxonomy, hybrid extraction, evaluation against the original method ([docs/nlp.md](docs/nlp.md)) | ✅ |
| 4 | Data engineering: ingestion, validation, ETL ([docs/data_engineering.md](docs/data_engineering.md), [docs/data_quality.md](docs/data_quality.md)) | ✅ |
| 5 | Embeddings, FAISS vector index, BM25 keyword index ([docs/retrieval.md](docs/retrieval.md)) | ✅ |
| 6 | RAG assistant: hybrid retrieval, reranking, SQL facts, verified LLM answers (Groq / Anthropic / local) ([docs/rag.md](docs/rag.md)) | ✅ |
| 7 | NL2SQL: safe read-only SQL generation with validation, repair and verified explanations ([docs/nl2sql.md](docs/nl2sql.md)) | ✅ |
| 8 | Resume analyser: PDF/DOCX parsing, skill inventory, transparent readiness score, gap roadmap; privacy-first ([docs/resume.md](docs/resume.md)) | ✅ |
| 9 | Forecasting: 7 models (baselines, exponential smoothing, ARIMA, Prophet) compared by rolling-origin backtests, empirical intervals ([docs/forecasting.md](docs/forecasting.md), [results](docs/evaluation/forecasting.md)) | ✅ |
| 10 | Knowledge graph: NetworkX graph, centrality, Louvain communities, learning paths ([docs](docs/knowledge_graph_and_recommendations.md)) | ✅ |
| 11 | Career recommendations: transparent compatibility score, prioritised roadmap, evidence ([docs](docs/knowledge_graph_and_recommendations.md)) | ✅ |
| 12 | Streamlit frontend: 11 pages (analytics, trends, roles, evidence, assistant, NL2SQL, graph, careers, resume, forecasting, evaluation) | ✅ |
| 13 | Evaluation centre: retrieval, NL2SQL, assistant, recommendations, forecasting and skill extraction measured on gold sets and held-out data ([docs/evaluation](docs/evaluation/README.md)) | ✅ |
| 14 | Docker: one CPU-only image, PostgreSQL + API + dashboard with Compose, health checks, read-only NL2SQL role ([docs/deployment.md](docs/deployment.md)) | ✅ |

## Screenshots

| Executive Overview | Skill Trends |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Trends](docs/screenshots/trends.png) |
| **Role comparison** | **Evidence search** |
| ![Roles](docs/screenshots/roles_compare.png) | ![Evidence](docs/screenshots/evidence.png) |
| **Forecasting Centre** | **Model evaluation** |
| ![Forecasting](docs/screenshots/forecasting.png) | ![Evaluation](docs/screenshots/evaluation.png) |

## Measured results

All from scripts in `backend/evaluation/`; methods, baselines and caveats in [docs/evaluation](docs/evaluation/README.md).

| Component | Result |
|---|---|
| Skill extraction | F1 0.967 vs 0.133 / 0.241 for the original notebook's methods (labels pending human review) |
| Evidence retrieval | nDCG@10 0.884 hybrid + reranker vs 0.757 keyword-only (40 queries) |
| Ask the Data (NL2SQL) | 23/26 correct result tables, 6/6 unsafe or unanswerable questions declined |
| AI assistant | every answer shown has traceable numbers and valid citations; out-of-scope questions declined |
| Career recommendations | actual role in the top 3 for 67.6% of held-out postings (majority baseline 28.9%) |
| Forecasting | exponential smoothing beats the naive baseline on 90% of real skills (~12% lower error) |

## Datasets

| Source | Rows | Period | Notes |
|---|---|---|---|
| [Kaggle Job Description Dataset](https://www.kaggle.com/datasets/ravindrasinghrana/job-description-dataset) (original project) | 1,615,940 | Sep 2021 – Sep 2023 | Synthetic: 376 fixed role texts, no time signal |
| [lukebarousse/data_jobs](https://huggingface.co/datasets/lukebarousse/data_jobs) (Apache-2.0) | 785,741 | Jan – Dec 2023 | Real postings for data and tech roles with extracted skills; no description text |

See `data/raw/README.md` for where to place the files.

## Important: about the original dataset

The original Kaggle dataset is **synthetic**. Each role has one fixed skills and description text, and there is no
measurable change over time. The original notebook's "growing skills" result is also affected by unnormalised partial
years. See [docs/audit.md](docs/audit.md). SkillScope therefore treats it as one source among several and adds a
real-world dataset for trend analysis. Every result states which source it comes from.

## Quick start with Docker

```bash
cp .env.example .env    # set POSTGRES_PASSWORD and SKILLSCOPE_READONLY_PASSWORD; an LLM key is optional
docker compose up -d --build
docker compose run --rm api python -m backend.ingestion.pipeline all     # load the data (datasets in data/raw)
docker compose run --rm api python -m backend.embeddings.indexing all    # build the search indexes
docker compose restart api
```

Dashboard: http://localhost:8501 · API docs: http://localhost:8000/docs. Details, configuration and
operations: [docs/deployment.md](docs/deployment.md).

## Architecture

```
 data/raw CSVs ─► ingestion + validation ─► PostgreSQL ◄─ SQL analytics, trend tests, forecasting
                  hybrid skill extraction      │  ▲         knowledge graph, recommendations
                                               │  └─ read-only role ◄─ NL2SQL (validated SELECTs)
                  passages ─► embeddings ─► FAISS + BM25 ─► hybrid retrieval + reranker ─► RAG assistant
                                                                          │
 Streamlit dashboard ◄──────────── FastAPI (one API for every feature) ◄──┘     LLM: Groq / Anthropic / none
```

* **Numbers come from SQL, never from the LLM.** The assistant and NL2SQL explanations are checked: every number
  in an answer must match a computed fact or query result, and every citation must exist; otherwise a
  template answer built from the same facts is shown.
* **Works without an LLM.** With `SKILLSCOPE_LLM_PROVIDER=none` everything runs locally: rule-based NL2SQL,
  template answers, all analytics, forecasting, graph, recommendations and resume analysis.
* **Privacy.** Resumes are parsed in memory, never stored as files, never logged and never sent to an LLM.

## Local setup (development)

Requirements: Python 3.12 and PostgreSQL 15 or newer.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU-only machines
pip install -r requirements-dev.txt
python -m spacy download en_core_web_sm
python -m nltk.downloader stopwords
cp .env.example .env          # then set your database credentials
```

Create the databases and roles (adjust the passwords to match `.env`):

```sql
CREATE ROLE skillscope LOGIN PASSWORD '...';
CREATE ROLE skillscope_readonly LOGIN PASSWORD '...';
CREATE DATABASE skillscope OWNER skillscope;
CREATE DATABASE skillscope_test OWNER skillscope;
```

```bash
alembic upgrade head                  # create the schema
python -m backend.ingestion.pipeline all   # load both datasets, extract skills, aggregate (~10 min)
python -m backend.embeddings.indexing all  # passages, embeddings, FAISS + BM25 indexes (~15-20 min on CPU)
uvicorn backend.main:app --reload     # API docs: http://localhost:8000/docs
streamlit run frontend/app.py         # dashboard: http://localhost:8501 (needs the API running)
pytest                                # test suite (uses skillscope_test)
python -m backend.evaluation.nlp_evaluation   # one of the evaluations; all are listed in docs/evaluation
```

## Project layout

```
backend/            FastAPI app, configuration, database models and migrations
  ingestion/        source adapters, validation, resumable loading, NLP extraction stage
  nlp/              skill taxonomy, hybrid extractor, semantic matcher, original-method baseline
  analytics/        SQL aggregations (monthly skill stats, co-occurrence), data-quality report
  embeddings/       passage building, resumable batch embedding, index build CLI
  vector_store/     FAISS vector store and BM25 keyword index
  rag/              assistant: query parsing, SQL facts, hybrid retrieval, LLM providers, verification
  nl2sql/           natural language to SQL: generator, validator, read-only executor
  knowledge_graph/  NetworkX skill/role graph, centrality, communities, learning paths
  recommendations/  role matching, compatibility scoring, learning roadmap
  resume_analyzer/  resume parsing (PDF/DOCX), skill inventory, readiness and gap analysis
  forecasting/      SQL time series, forecasting models, rolling-origin backtesting
  evaluation/       gold sets, evaluation scripts and measured results (results/*.json)
frontend/           Streamlit dashboard (calls the API only; never the database)
  components/       theme (validated colour palette), API client, chart and UI components
  views/            one file per page
docker/             container entry point, health check, database role setup
notebooks/          original_analysis.ipynb: the original notebook, unchanged
docs/               audit and methodology documentation
data/raw/           datasets (git-ignored); see data/raw/README.md
tests/              pytest suite
```
