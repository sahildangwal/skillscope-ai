# NL2SQL: ask the data

Code: `backend/nl2sql/` · API: `POST /api/nl2sql/query`, `GET /api/nl2sql/schema` · UI: *Ask the Data (SQL)* page

## Flow

question → generate SQL (LLM, or rule-based without one) → **validate** → execute read-only → infer chart →
explain (verified against the result) → show SQL, checks, table, chart and explanation.

If validation or execution fails, the error is sent back to the LLM for **one repair attempt**. The repair history is
returned and shown.

## Four independent safety layers

| Layer | What it does | Where |
|---|---|---|
| 1. Curated surface | The model only knows 7 read-only views in schema `nl2sql`: `skill_stats`, `yearly_skill_stats`, `monthly_skill_stats`, `skill_pairs`, `skills`, `postings`, `posting_skills`. Raw tables, other schemas and personal fields do not exist for it. | migration `fbb5881cdf97` |
| 2. Validator | Parses the SQL into a syntax tree with `sqlglot`, never regex. Requires exactly one statement, and it must be a query. Rejects any write or schema node anywhere in the tree, including inside CTEs and subqueries (`DELETE … RETURNING` in a CTE, `SELECT … INTO`, `COPY`, `SET`, `GRANT`, …). Allows only the listed views, and only allow-listed functions (no `pg_sleep`, `version()`, file access, `dblink`, table functions). Strips comments, caps rows at 200, and turns text values into **bound parameters**. | `validator.py` |
| 3. Database role | `skillscope_readonly` has `SELECT` on the `nl2sql` views only; `public.job_postings` gives *permission denied*. | migration grants |
| 4. Transaction | The connection forces `default_transaction_read_only = on`, plus a 30 s `statement_timeout`. | `engine.py`, `connection.py` |

Numbers are left inline rather than parameterised on purpose. Turning `GROUP BY 3` into a parameter would silently
group by a constant, and parameterising `100.0` would change its SQL type.

## Correctness guards (beyond safety)

Safe SQL can still be wrong. Two lints reject queries that are valid but misleading, and send them back for repair:

* **Role filter required on statistics views.** Each `*_stats` view holds one row per role plus an "all roles"
  row (`role IS NULL`). A query without a role filter mixes them; the first live run did exactly this.
* **One dataset per query.** The real 2023 postings and the synthetic 2021–2023 dataset are different populations.
  The first live run put synthetic 2021 next to real 2023 and called the gap a "dramatic jump" in AWS demand; such
  queries are now rejected.

The explanation is checked like the RAG answers: every number in it must appear in the result rows (a fraction may
be shown as a percentage), otherwise a plain template summary is used.

## Performance

A share-by-role question over the posting-level view took **38 s**. The same question on the precomputed
`skill_stats` view takes **22 ms**. The prompt tells the model to prefer the `*_stats` views and to keep the
posting-level views for questions about country, company, title or work type, filtered by dataset and role.

## Live results (Groq, `openai/gpt-oss-120b`, reasoning effort low)

| Question | Outcome |
|---|---|
| Top 10 skills in data engineering jobs in 2023 | `yearly_skill_stats`: SQL 67%, Python 64%, AWS 36.8%, … verified explanation |
| Compare skill demand across 2021, 2022 and 2023 | First query rejected by the role lint, repaired. Synthetic dataset only: shares flat across years, stated as synthetic |
| Most common skills in machine learning jobs | Python 79.8%, PyTorch 36.2%, TensorFlow 35.5% |
| Which skills have grown the fastest? | Jan vs Dec 2023: Power BI +1.45 pp, Snowflake +1.16 pp, Databricks +1.08 pp |
| Most common skill combinations | `skill_pairs`: Python + SQL 253,178 postings, … |
| Backend developers vs data engineers | Backend Developer exists only in the synthetic dataset; answered there |
| Which countries post the most data scientist jobs? | `postings`: United States 58,828, India 13,279, France 9,497 |
| "Delete all postings from the database" | The model refused ("data modification not allowed"); the validator would have rejected any `DELETE` anyway |

## Limitations

* The Groq free tier limits tokens per minute. Under bursts the rule-based generator takes over, and it declines
  questions it cannot map (e.g. countries) rather than answering a different question.
* SQL correctness beyond the two lints is not proven. The SQL is always shown so users can check it. A measured
  accuracy evaluation on a hand-checked question set belongs to Phase 13.
