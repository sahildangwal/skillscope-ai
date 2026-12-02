# RAG assistant

Code: `backend/rag/` · API: `POST /api/assistant/chat`, `POST /api/assistant/query`, `GET /api/assistant/status` ·
UI: *AI Job Market Assistant* page

## Design principle: SQL computes, the LLM explains

Statistics questions ("how often", "how has X changed") need exact numbers, and language models are unreliable at
arithmetic and recall. So the assistant never lets the LLM produce a number:

1. The question is parsed deterministically into entities and an **intent**.
2. The intent runs fixed, parameterised **SQL** (the same analytics queries as the dashboard). Every result
   becomes a numbered **fact** (`F1`, `F2`, …) that records its query function and parameters, so it can be traced and
   re-run.
3. **Hybrid retrieval** finds real posting texts (`P1`, `P2`, …) as supporting evidence.
4. The LLM writes the answer from the facts and passages only, citing them.
5. The answer is **verified**. Every number must match a fact (within rounding) and every citation must exist. If
   not, the answer is rejected and a template answer built from the same facts is shown, with the reason.

## Pipeline

| Step | Module | Details |
|---|---|---|
| Parse | `query_processor.py` | Skills via the Phase 3 extractor. Roles via name patterns ("data engineers", "data engineering", "machine learning jobs"). Categories, years and dataset. Intents: `top_skills`, `skill_demand`, `compare_skills`, `associated`, `skill_trend`, `trend_overview`, `compare_roles`. Follow-ups ("and for data scientists?") inherit the previous turn's entities. |
| Unknown roles | `query_processor.py` | "AI engineer" is not a role in the data. It is mapped to the nearest role by embedding similarity **only** if the match is strong (cosine ≥ 0.70 and ≥ 0.03 ahead of the runner-up), e.g. AI engineer → Machine Learning Engineer (0.73). Otherwise the assistant says the role is missing and lists the nearest ones ("blockchain developer" → Server Developer scores 0.69, which is not a real equivalent). |
| Facts | `analysis.py` | One handler per intent. Real data uses the "postings that list skills" denominator; the synthetic original dataset uses the original 32-title IT subset and always carries a warning. |
| Retrieval | `hybrid_search.py` | Several query variants: the question, an entity expansion, a role template, plus 2 LLM paraphrases when an LLM is configured. Each runs through FAISS (semantic) and BM25 (keyword). Results are merged with **Reciprocal Rank Fusion** (k = 60), filtered by dataset and role, then **reranked** by a cross-encoder (`ms-marco-MiniLM-L-6-v2`). |
| Answer | `answer_generator.py` | The system prompt restricts the model to facts and passages, requires one citation per claim and forbids computing numbers. Recent turns give conversational context. |
| Verify | `citations.py` | Extracts every number and citation. Allowed: fact values (±0.05 at one decimal, ±0.5 for whole numbers), numbers in the question, in cited passages or in SkillScope's own notes, years, and counts ≤ 12. An answer citing no fact is rejected as ungrounded. |
| Confidence | `assistant.py` | **high**: real data, enough postings, a direct match. **medium**: synthetic data, a small sample (< 500 postings) or a substituted role. **low**: passages only. **insufficient**: unknown role, off-topic question, or no data and no relevant postings. The reasons are shown with every answer. |

## LLM providers

`backend/rag/llm.py` exposes one interface with three providers, chosen in `.env`:

| `SKILLSCOPE_LLM_PROVIDER` | Talks to | Key |
|---|---|---|
| `none` | nothing: template answers (local mode) | none |
| `groq` | Groq's OpenAI-compatible API (used in development: `openai/gpt-oss-120b`) | `GROQ_API_KEY` |
| `openai_compatible` | OpenAI, Ollama, vLLM, … (`SKILLSCOPE_LLM_BASE_URL`) | `SKILLSCOPE_LLM_API_KEY` |
| `anthropic` | Claude via the official `anthropic` SDK (default `claude-opus-5-5`, effort `low`, server-side refusal fallback enabled) | `ANTHROPIC_API_KEY` |

Keys are read server-side only, never sent to the frontend and never logged. Any provider failure (rate limit,
network, refusal) falls back to the template answer with a visible warning. A short rate limit (retry-after ≤ 10 s) is
retried once.

## Behaviour on the ten example questions (live run with Groq)

| # | Question | Result |
|---|---|---|
| 1 | Programming languages in data engineering jobs | Verified LLM answer: SQL 67.0%, Python 64.0%, Java 21.1%, … of Data Engineer postings |
| 2 | Python demand 2021 → 2023 | States the real data covers 2023 only and the original data is synthetic; within 2023 Python is *stable* |
| 3 | Emerging technologies in ML jobs | Reports that no skill in Machine Learning Engineer postings meets the "emerging" criteria |
| 4 | Python vs Java across roles | Per-role shares for 10 roles, chart |
| 5–6 | Skills associated with Spark / SQL | Conditional shares and lift (e.g. Hadoop with Spark: lift 4.34) |
| 7 | Cloud requirements evolving | 10 cloud skills tested: 2 declining (IBM Cloud, Heroku), 8 stable |
| 8 | Declining technologies | R, Spark, Java, Hadoop, Scala, Kafka with fitted changes and the one-year caveat |
| 9 | AI engineer requirements | No such role; answered for Machine Learning Engineer, flagged, confidence *medium* |
| 10 | Data scientist vs data engineer | Side-by-side shares (R 41.0% vs 7.5%, Kafka 2.5% vs 17.2%, …) |

Off-topic ("best pizza topping") and missing roles ("prompt engineer") return *insufficient* without inventing an answer.

## Known limitations

* Intent detection is rule-based. Unusual phrasings can fall back to `top_skills`; the "How this answer was
  produced" panel shows what was recognised.
* Retrieval quality (Precision@K, MRR) and answer groundedness have not been measured yet. That is Phase 13, which
  needs a hand-checked question set.
* The Groq free tier limits tokens per minute; bursts of questions can fall back to template answers.
