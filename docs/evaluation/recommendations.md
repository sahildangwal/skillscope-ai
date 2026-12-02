# Recommendation evaluation

_Generated 2026-12-02T16:55:24+00:00 by `python -m backend.evaluation.recommendation_eval` on 2,000 real postings with at least 3 skills (fixed hash sample, offset 2,000)._

The roadmap order was chosen on a separate development sample (offset 0); the numbers below come from a disjoint test sample that was not used for any design decision.

## 1. Ranking the posting's actual role from its skills

| Method | Top-1 | Top-3 | MRR | Top-1 (seniority collapsed) | Top-3 (collapsed) |
|---|---|---|---|---|---|
| compatibility_score | 27.2% | 67.6% | 0.513 | 38.6% | 80.1% |
| coverage_only | 22.1% | 62.5% | 0.476 | 43.1% | 84.8% |
| largest_role | 28.9% | 28.9% | 0.289 | 37.4% | 37.4% |

`largest_role` always answers Data Engineer. Ten roles, so a random guess has top-1 10%.

Most frequent mistakes (actual role → ranked first):

* Data Analyst → Business Analyst: 170
* Data Engineer → Software Engineer: 118
* Data Engineer → Cloud Engineer: 83
* Data Analyst → Data Scientist: 64
* Data Scientist → Data Analyst: 64
* Senior Data Engineer → Data Engineer: 60
* Data Analyst → Senior Data Analyst: 58
* Data Engineer → Business Analyst: 57

## 2. Recovering a hidden skill

2,000 postings; one known skill hidden at random. The hidden skill is among the role's candidate skills (named in ≥ 5% of the role's postings) in 79% of cases; the rest are niche skills no method here can suggest.

`roadmap` is the product's order (priority tier, then share + affinity to your skills); `roadmap_share_order` is the earlier order (priority tier, then share) on the same core skills.

| Method | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| roadmap | 29.1% | 44.8% | 52.5% | 0.388 |
| roadmap_share_order | 27.3% | 42.8% | 49.9% | 0.370 |
| role_popular | 27.3% | 43.0% | 50.7% | 0.385 |
| global_popular | 22.4% | 35.9% | 44.9% | 0.334 |
| cooccurrence | 30.6% | 47.7% | 57.6% | 0.425 |
