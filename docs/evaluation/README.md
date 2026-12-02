# Evaluation centre (Phase 13)

Every AI component is measured against data it was not tuned on, or, where that was not possible, the
report says so. Every number below comes from a script in `backend/evaluation/` (or
`backend/forecasting/evaluation.py`) and is written to `backend/evaluation/results/*.json`. The Model
Evaluation page and `GET /api/evaluation/metrics` read those files; nothing is typed in by hand.

| Component | What is measured | Headline result | Report |
|---|---|---|---|
| Skill extraction | Precision / recall / F1 on hand-labelled role texts, test split | Hybrid F1 **0.967** vs 0.133 / 0.241 for the original notebook's methods (skills field; labels pending human review) | [skill_extraction.md](skill_extraction.md) |
| Evidence retrieval | P@K, MRR, nDCG@10 on 40 queries with rule-based relevance | Hybrid + reranker nDCG@10 **0.884** vs 0.757 keyword-only | [retrieval.md](retrieval.md) |
| Ask the Data (NL2SQL) | Execution accuracy on 26 questions with reference SQL; 6 must-decline questions | Groq LLM **23/26** correct, **6/6** declined, 0 unsafe statements executed | [nl2sql.md](nl2sql.md) |
| AI assistant | Question understanding, verified answers, refusals on 20 questions | 100% of answers shown verified; 6/6 out-of-scope declined (after fixes, see history) | [assistant.md](assistant.md) |
| Career recommendations | Role ranking and hidden-skill recovery on 2,000 held-out real postings | Top-3 role 67.6% vs 28.9% for the majority baseline; roadmap MRR 0.388 vs 0.370 before | [recommendations.md](recommendations.md) |
| Forecasting | Rolling-origin backtest, 30 skills per dataset | Exponential smoothing beats naive on 90% of real skills, ~12% lower error | [forecasting.md](forecasting.md) |

## Run everything

Each script is independent; the LLM-based ones need a provider configured (see the main README) and pause
between calls to respect free-tier rate limits.

```bash
python -m backend.evaluation.nlp_evaluation              # skill extraction (seconds)
python -m backend.evaluation.retrieval_eval              # retrieval (about 2 min)
python -m backend.evaluation.nl2sql_eval --generator both   # NL2SQL (about 5 min with an LLM)
python -m backend.evaluation.assistant_eval              # assistant (about 3 min with an LLM)
python -m backend.evaluation.recommendation_eval         # recommendations (about 2 min)
python -m backend.forecasting.evaluation --top 30        # forecasting (about 15 min)
```

## Findings worth knowing

**Retrieval.** Hybrid search beats keyword-only search by +0.090 nDCG@10 (95% interval +0.042 to +0.145), and
hybrid + reranker beats both single methods. Keyword search fails on synonyms and abbreviations ("postgres",
"sklearn": nDCG@10 0.489 on those queries), which is the reason for the semantic half. The reranker's gain
over plain hybrid (+0.037) is **not established** on 40 queries: its interval includes zero. It helps on
real-data queries (0.830 → 0.910) and slightly hurts on the short synthetic role texts (0.868 → 0.852), and
it costs about half a second per query.

**NL2SQL.** The LLM's three misses: two are correct answers in another shape (2021 and 2023 only for
"between 2021 and 2023"; January and December as one wide row), counted as misses because matching is
strict. The third is a wrong refusal (it claimed a view had no dataset column). Results vary between runs:
an earlier run scored 24/26. The offline rule-based generator is a fallback for questions about skills and
roles only (11/26); it declines what it cannot answer instead of answering a different question.

**Assistant.** Run 1 found two real parser bugs: "Excel" was not recognised in a question without a
technology cue word, and occupations with no tech suffix (pastry chef, airline pilots) were not detected as
unknown roles, so the assistant answered with general statistics. Both were fixed in general form. Because
the same questions were visible while fixing, the 100% figures are optimistic. The verification step is the
system's own check: it proves the numbers and citations trace back to data, not that the prose is helpful.
The LLM's answer was rejected by verification for 2 of 14 questions (it wrote a number, 15 and 4%, that
is in no computed fact); the template answer built from the same facts was shown instead.

**Recommendations.** No hiring outcomes exist, so two proxies are used. Ranking the posting's actual role
first (27.2%) is no better than always guessing the largest role (28.9%), because neighbouring roles ask for
nearly the same skills (Data Analyst vs Business Analyst, senior vs non-senior); top-3 (67.6%) and MRR are
far better. The evaluation showed the roadmap was no better than listing the role's most common skills.
Ordering within each priority tier by share **plus affinity to the user's skills** was chosen on a
development sample and confirmed on a disjoint test sample (MRR 0.370 → 0.388). Pure co-occurrence scores
higher still (0.425) but would ignore how much the role demands a skill, so the roadmap does not use it alone.

**Performance.** The evaluation also exposed that PyTorch's default of one thread per visible core made a
single sentence embedding take about 0.5 s in this container (10 ms with 2 threads). The thread count is now
set to half the cores by default (`SKILLSCOPE_TORCH_THREADS`), and role-profile embeddings are cached, which
made career recommendations about 40× faster.

## Limitations of the evaluation itself

* **Small gold sets.** 40 retrieval queries, 26 + 6 NL2SQL questions, 20 assistant questions. Differences of
  a few points are within noise; the retrieval report gives bootstrap intervals for that reason.
* **Labels by the builder.** Gold labels and reference SQL were written by the same AI assistant that built the
  system. Relevance rules and reference queries were written before the systems were run, which limits but
  does not remove that bias. Human review would strengthen them.
* **Development and test overlap.** Where a component was changed after its first evaluation run (rule-based
  NL2SQL, assistant parser), the first run is kept and reported. Only the recommendation change was validated
  on a separate held-out sample.
* **Proxies.** Recommendation quality is measured with proxy tasks on postings, not career outcomes.
* **LLM variance.** LLM-based results change between runs and with the provider's model version.
