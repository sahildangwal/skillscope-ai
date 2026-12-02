# Phase 1 — Audit of the original project

Original repository: <https://github.com/sahildangwal/evolution-of-tech-job-skills-using-job-postings-big-data>
Original notebook (unchanged, byte-identical copy): [`notebooks/original_analysis.ipynb`](../notebooks/original_analysis.ipynb)

## 1. Original repository contents

| File | Notes |
|---|---|
| `README.md` | Project summary, Kaggle dataset link. |
| `Skills_Trend.ipynb` | The whole analysis: 33 procedural cells, no reusable functions. |
| `requirements.txt` | A full dump of a Windows environment (TensorFlow, pygame, pywin32, …). Most packages are never imported, and the file cannot be installed on Linux or Python 3.13. Superseded by this project's pinned requirements. |

## 2. Original methodology (cell by cell)

1. Load `job_descriptions.csv` (Kaggle "Job Description Dataset"): 1,615,940 rows × 23 columns.
2. Keep 7 columns: Job Title, Role, Job Description, skills, Responsibilities, Job Posting Date, Work Type.
3. Flag "IT" jobs using a hand-written list of 32 job titles. This gives **386,493 rows**, the source of the README's "380,000+".
4. Descriptive statistics: postings per year, work type, top titles and roles, with plots.
5. "Skill extraction": `skills.str.split(',')`, then count.
6. Cleaning of the `skills` column only: lower-casing, a regex, NLTK stopwords, spaCy lemmas (35 min).
7. TF-IDF (`TfidfVectorizer`, unigrams) on the cleaned skills, giving 382 features; scores summed across postings to rank "skills".
8. Trends: summed TF-IDF per calendar year, `pct_change()` between years, line chart and heatmap.

## 3. Dataset: actual schema and measured properties

Columns: `Job Id, Experience, Qualifications, Salary Range, location, Country, latitude, longitude, Work Type, Company Size, Job Posting Date, Preference, Contact Person, Contact, Job Title, Role, Job Portal, Job Description, Benefits, skills, Responsibilities, Company, Company Profile`.

* Date range: 2021-09-15 to 2023-09-15. 2021 has 4 months, 2022 has 12, 2023 has 9 (IT subset).
* No duplicate `Job Id`s and no duplicate rows. The only missing values are 5,478 blank `Company Profile` entries.
* **The dataset is synthetic:**
  * Each of the 376 `Role` values has exactly one `skills`, one `Job Description` and (almost) one `Responsibilities` text. The IT subset has 79 roles, so 79 distinct texts.
  * Categorical fields are uniformly distributed (each work type about 323k rows, each qualification about 161k, each country about 7.6k).
  * There is no time signal. A chi-square test of role share against year gives p = 0.33. No role's share changes by more than 0.2 percentage points between 2021 and 2023, and monthly posting volume is flat (14.8k–16.6k per full month).
  * Coverage of modern technologies is thin. Across the 79 IT role texts, Kafka, Airflow, Databricks, NLP, generative AI, LLMs and Scala never appear. Spark appears in 3 texts and machine learning in 2.
  * "AI Engineer", "Cloud Engineer" and "Software Engineer" do not exist as `Role` values. "Software Engineer" exists as a `Job Title`.

## 4. Limitations found in the original analysis

| # | Issue | Effect |
|---|---|---|
| L1 | Comma-splitting `skills`, although the field has no consistent separator | The top "skills" include whole sentences and fragments such as `CCNA)`. |
| L2 | Unigram TF-IDF summed across postings | It ranks words, not skills ("design", "datum", "tool", "skill"). Multi-word skills such as "machine learning" are split. |
| L3 | Year totals not normalised for partial years | **All "top growing" 2023 skills show about −25%** because 2023 has fewer postings than 2022, not because demand fell. Shares per month (count / total postings) are needed. |
| L4 | No taxonomy or synonym handling | "JS" and "JavaScript", or "AWS" and "Amazon Web Services", are counted separately. |
| L5 | 35-minute NLP pass over 386k copies of 79 texts | Correct but wasteful. Identical texts should be processed once. |
| L6 | Synthetic data with no time signal | Trend conclusions cannot reflect the real market. |
| L7 | No evaluation | Extraction quality is never measured. |

## 5. Reusable parts

* The 32-title IT definition, kept as `job_postings.is_it_original` so new results can be compared with the original subset.
* The `basic_clean` + spaCy lemma recipe and the TF-IDF ranking, kept as the **baseline** method in the extraction evaluation (method `baseline`).

## 6. How the project is extended

* A multi-source pipeline: the original dataset (flagged `is_synthetic`) plus a real-world postings dataset, never mixed silently.
* De-duplicated text storage (`job_documents`), so NLP and embeddings run once per distinct text.
* Hybrid skill extraction (taxonomy and aliases, context rules, semantic matching) evaluated against a hand-labelled gold set, compared with the baseline.
* Trends computed as shares of monthly postings, with significance tests, fixing L3.
* RAG, NL2SQL, knowledge graph, resume analysis, recommendations and forecasting built on the same database. Every number shown comes from a SQL query.
