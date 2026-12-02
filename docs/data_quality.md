# Data quality report

_Generated 2026-12-02T07:02:27+00:00 by `python -m backend.analytics.data_quality` from the loaded database. All figures are query results._

## Kaggle Job Description Dataset (`kaggle_job_descriptions`) (synthetic)

| Metric | Value |
|---|---|
| Rows read | 1,615,940 |
| Postings stored | 1,615,940 |
| Exact duplicates skipped | 0 |
| Rows rejected | 0 |
| Probable duplicates (same title, company, location, day): extra copies | 81 in 81 groups |
| Distinct texts (documents) | 376 |
| Roles | 376 |
| Date range | 2021-09-15 to 2023-09-15 |
| Postings without a date | 0 |
| Postings in the original 32-title IT subset | 386,493 |
| Distinct canonical skills found | 216 |
| Postings with no recognised skill | 816,644 (50.5%) |
| …of which in the IT subset | 3,438 of 386,493 (0.9%). The rest are non-technical roles; the taxonomy covers technology skills only |
| Skill rows by extraction method | context: 29, rule: 710 |

**Rejected rows by reason:** {}

**Field warnings (rows kept, field set to NULL or noted):** {"missing_company_profile": 5478}

**Postings per month:** 2021-09: 35,207, 2021-10: 68,726, 2021-11: 66,492, 2021-12: 68,519, 2022-01: 68,723, 2022-02: 61,334, 2022-03: 68,722, 2022-04: 66,328, 2022-05: 68,364, 2022-06: 66,257, 2022-07: 69,015, 2022-08: 67,945, 2022-09: 66,174, 2022-10: 68,513, 2022-11: 66,072, 2022-12: 68,711, 2023-01: 68,554, 2023-02: 61,864, 2023-03: 68,399, 2023-04: 66,122, 2023-05: 69,000, 2023-06: 66,465, 2023-07: 68,579, 2023-08: 68,540, 2023-09: 33,315

## data_jobs (Luke Barousse) (`lukebarousse_data_jobs`)

| Metric | Value |
|---|---|
| Rows read | 785,741 |
| Postings stored | 785,640 |
| Exact duplicates skipped | 101 |
| Rows rejected | 0 |
| Probable duplicates (same title, company, location, day): extra copies | 10,364 in 9,210 groups |
| Distinct texts (documents) | 177,563 |
| Roles | 10 |
| Date range | 2023-01-01 to 2023-12-31 |
| Postings without a date | 0 |
| Postings in the original 32-title IT subset | 0 |
| Distinct canonical skills found | 223 |
| Postings with no recognised skill | 120,358 (15.3%) |
| Skill rows by extraction method | source: 1,300,838 |

**Rejected rows by reason:** {}

**Field warnings (rows kept, field set to NULL or noted):** {"no_skills_listed": 117037, "salary_available": 32665}

**Postings per month:** 2023-01: 91,816, 2023-02: 64,571, 2023-03: 64,073, 2023-04: 62,916, 2023-05: 52,101, 2023-06: 61,566, 2023-07: 63,767, 2023-08: 75,145, 2023-09: 62,350, 2023-10: 66,600, 2023-11: 64,443, 2023-12: 56,292
