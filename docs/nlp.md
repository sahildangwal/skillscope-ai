# NLP: skill taxonomy and hybrid extraction

Code: `backend/nlp/` · Taxonomy: `backend/nlp/data/taxonomy.yaml` · Evaluation: [evaluation/skill_extraction.md](evaluation/skill_extraction.md)

## Why the original method needed replacing

The original notebook split the `skills` column on commas, then ranked lemmatised unigrams by summed TF-IDF.
The `skills` text has no consistent separator, so comma-splitting yields sentence fragments as "skills".
Unigrams cannot represent multi-word skills ("machine learning" becomes "machine" + "learning").
Lemmatisation turned "data" into "datum", which topped the original ranking.
Measured on held-out gold labels, the two original variants reach F1 = 0.133 and 0.241 (see the evaluation report).

## Canonical taxonomy

* 403 canonical skills in 19 categories (programming languages, data engineering, AI & ML, cloud, databases,
  DevOps, cybersecurity, BI, testing, UX/UI, networking, …). Each skill has aliases and a short description.
* Built from (a) all 252 skill tokens of the real-world `data_jobs` dataset, (b) the categories required by the
  project brief, and (c) technical practices found in the dev split of the original dataset.
* **Coverage of real data:** 240 of 252 `data_jobs` tokens map to a canonical skill, covering 99.03% of skill
  mentions. The 12 unmapped tokens are listed with reasons (e.g. `flow` and `wire` are too ambiguous).
* Alias types:
  * `aliases`: case-insensitive free-text forms ("js", "amazon web services", "data pipelines").
  * `amb`: exact-case forms that are ordinary English words ("Java", "Go", "R", "Spark", "Swift", "Excel"); context-validated.
  * `cs`: exact-case forms with no context check ("IT support", so "it supports" is not matched).
  * `tokens`: forms accepted only when normalising an already-extracted skill list (e.g. `data_jobs`' "word" → Microsoft Word), never in prose.
* **Validated on load:** duplicate names, an alias claimed by two skills, unknown categories, and compound aliases that join
  two different skills ("debugging and troubleshooting", which would hide one skill) all raise an error.
* Relationships in the taxonomy are curated knowledge. They are kept separate from relationships observed in data.

## Hybrid extractor

| Layer | Method | Notes |
|---|---|---|
| 1. Rules | Longest-match alias dictionary with technology-aware boundaries | "C" is not matched inside "C++"; ".NET" is not matched inside "ASP.NET"; plural forms are matched for concept skills |
| 2. Context | spaCy POS tags + nearby cue words + nearby technical skills | Rejects "excel at", "go to market", "R&D", "spark innovation", "island of Java"; single letters (R, C) need a programming cue |
| 3. Semantic | `all-MiniLM-L6-v2` embeddings of noun phrases vs. skill names and descriptions | Threshold tuned on the dev split |

Every match records its skill, category, method, confidence, character span, matched text and field, so analytics and
RAG answers can cite the exact evidence.

### Finding: the semantic layer is off for job postings

Threshold tuning on the dev split selected 0.95, the top of the grid: any lower threshold reduced F1.
On the first test run the semantic layer made 7 additions and only 2 were correct. Most were vague phrases such as
"optimize performance". So `HybridSkillExtractor` runs without the semantic layer by default.
`SemanticSkillMatcher.match_terms` is still used where vocabulary varies more: mapping free-form resume and
user terms to canonical skills (Phase 8). It will be evaluated separately there.

## Evaluation summary (held-out test split, run 2)

| System | Scope | Precision | Recall | F1 |
|---|---|---|---|---|
| Original comma split | skills field | 0.241 | 0.092 | 0.133 |
| Original TF-IDF terms | skills field | 0.172 | 0.406 | 0.241 |
| Hybrid (rules + context) | skills field | 0.995 | 0.940 | 0.967 |
| Hybrid (rules + context) | full text | 0.956 | 0.911 | 0.933 |

The strictest estimate is run 1 (before dev-driven fixes): F1 0.960 on the skills field and 0.910 on full text.

### Limitations: read before quoting these numbers

* **Easy corpus.** The 79 texts are short, templated and clean (synthetic data). Scores on real, messy postings will be
  lower. The real-world dataset has no description text, so it cannot be used to measure extraction.
* **Same-author bias.** The gold labels, taxonomy and rules were written by the same AI assistant. The dev/test split
  and the written annotation guidelines reduce this bias but do not remove it. The gold file is marked
  `pending_human_review`.
* **Known error types:** implied skills ("Database Integration"), skills missing from the taxonomy (SEO,
  benchmarking), and build-versus-design ambiguity ("develop user interfaces" is matched as UI Design).
