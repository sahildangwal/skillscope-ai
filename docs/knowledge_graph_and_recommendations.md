# Knowledge graph (Phase 10) and career recommendations (Phase 11)

Code: `backend/knowledge_graph/`, `backend/recommendations/` · API: `/api/knowledge-graph/*`,
`/api/recommendations/*` · UI: *Knowledge Graph*, *Career Recommendations*

## Knowledge graph

Built with NetworkX from the precomputed monthly statistics and co-occurrence tables, one graph per dataset, cached
in memory and rebuilt after ingestion. Shares use postings that list at least one skill as the denominator.

| Element | Origin | Definition |
|---|---|---|
| Skill node | observed | skills with ≥ 100 postings; attributes: postings, share, category |
| Role node | observed | the dataset's roles (original dataset: the 32-title IT subset) |
| Skill — skill | **observed** | co-occurrence with ≥ 200 shared postings and **lift > 1**. Attributes: lift, Jaccard, P(other ∣ skill), distance = 0.05 + (1 − Jaccard) |
| Role — skill | **observed** | the skill is named in ≥ 5% of the role's postings; attribute: share |
| Skill — category | **taxonomy** (curated) | membership in the curated skill taxonomy, not derived from data |

**Analytics (real 2023 data):** 194 skills, 3,166 positive associations, 10 roles.

* **Centrality.** Degree centrality: AWS 0.59, Python 0.54, Git 0.53. Betweenness (bridging skills): Python, AWS,
  SQL, Tableau.
* **Communities.** Louvain, weight = Jaccard, seed 7, modularity 0.31. It finds five coherent groups without being
  told: data engineering and cloud (SQL, Python, AWS, Spark…), BI and analyst tools (Excel, Tableau, Power BI…),
  DevOps (Git, Docker, Kubernetes…), ML libraries (TensorFlow, PyTorch, scikit-learn…) and web development
  (JavaScript, React, HTML…). 32 skills have no positive association and are reported separately rather than
  as one-skill "communities".
* **Learning paths.** The shortest path by distance, with intermediate steps restricted to skills in ≥ 1% of
  postings, e.g. SQL → Python → PyTorch. A path is a chain of skills that postings ask for **together**; it is not
  a verified teaching order, and the UI says so.

Bugs found and fixed during the build: conditional shares were stored relative to internal IDs, giving the wrong
direction (Python in Spark postings showed as 25% instead of 81%). Zero-length edges produced betweenness above 1.
Paths routed through niche tools (Excel → MicroStrategy → Spark).

## Career recommendations

**Input:** free-form skills normalised to the taxonomy in three steps: exact alias ("postgres" → PostgreSQL,
"amazon web services" → AWS), rule extraction ("excel spreadsheets" → Excel), then semantic similarity
(≥ 0.75).

**Compatibility score (0–100)** = weighted sum of components in [0, 1], all returned and shown:

| Component | Weight | Definition |
|---|---|---|
| coverage | 0.50 | Σ share of the role's core skills you have ÷ Σ share of all core skills (core = skills in ≥ 10% of the role's postings, 5–15 skills) |
| essential | 0.20 | fraction of the role's essential skills (≥ 30% of postings) you have |
| semantic | 0.15 | cosine similarity between your skill list and the role's skill profile (sentence embeddings) |
| demand | 0.10 | log(role postings) ÷ log(largest role's postings) |
| momentum | 0.05 | 0.5 + change in the role's share of all postings, first vs last quarter, clipped to [0, 1] |

The score measures how closely skills match what postings ask for. **It is not a probability of being hired**, and
it ignores experience, seniority and location; the UI states this next to every result.

**Roadmap:** the role's missing core skills in three priorities (1: ≥ 30% of postings, 2: 15–30%, 3: 10–15%),
ordered by how often the role asks for them. Ties go to skills positively associated (lift > 1) with one you
already have. Each item gives its reasons (share of postings, emerging or declining status from the trend test,
the association), and priority-1 items get a project idea (curated, labelled as such). Evidence: real postings for
the role that ask for the top missing skill and overlap most with your skills.

Results are stored in `recommendation_results` (input skills and scores only; no personal data).

**Example (real data):** Python + SQL + Pandas → Data Analyst 56.7, Data Scientist 55.1, Senior Data Scientist 54.9.
For Data Analyst: learn Excel (42.7% of postings), then Tableau, Power BI (emerging), R.

## Limitations

* The weights are a transparent design choice, not learned from outcomes; there is no data on who got hired.
  Ranking quality is to be evaluated in Phase 13.
* The real dataset has 10 roles, all data or tech; the synthetic original dataset adds the 32 IT titles' roles
  but with fixed, templated skill profiles.
* Associations are co-occurrence in postings, not causal or pedagogical relationships.
