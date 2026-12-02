"""The schema description given to the LLM (and shown in the API docs and UI)."""

SCHEMA_DOC = """PostgreSQL views (schema nl2sql). Only these exist. Prefer the precomputed *_stats views: they are fast.

dataset values: 'real' = 785,640 real 2023 job postings (data_jobs, 10 data/tech roles).
                'original_synthetic' = 1,615,940 synthetic postings (Kaggle, Sep 2021 to Sep 2023, 376 roles; every role
                has one fixed text, so it shows no real change over time).
A skill is counted once per posting. role IS NULL in *_stats views means "all roles of the dataset".

skill_stats(dataset, role, skill, category, postings, total_postings, total_postings_with_skills,
            share_of_postings_listing_skills)                       -- all-time per dataset/role/skill
yearly_skill_stats(dataset, year, role, skill, category, postings, total_postings, total_postings_with_skills,
                   share_of_postings_listing_skills)                -- per calendar year
monthly_skill_stats(dataset, month date, role, skill, postings, total_postings, total_postings_with_skills,
                    share_of_postings_listing_skills)               -- per month (month = first day)
skill_pairs(dataset, skill_a, skill_b, postings)                   -- postings naming both skills; skill_a < skill_b
skills(skill, category, description)                               -- the 403-skill taxonomy
postings(posting_id, dataset, role, job_title, company, country, work_type, posted_date, posted_month,
         posted_year, in_original_it_subset bool, lists_skills bool)          -- one row per posting (large)
posting_skills(posting_id, dataset, role, skill, category, posted_date, posted_month, posted_year, country,
               in_original_it_subset bool)                                     -- one row per (posting, skill) (large)

Notes:
- share_of_postings_listing_skills is a fraction 0-1 (postings / total_postings_with_skills). Multiply by 100 for %.
- Real roles: Data Analyst, Data Engineer, Data Scientist, Business Analyst, Software Engineer, Senior Data Engineer,
  Senior Data Scientist, Senior Data Analyst, Machine Learning Engineer, Cloud Engineer.
- Skill names are canonical, e.g. 'Python', 'SQL', 'Apache Spark', 'Apache Kafka', 'AWS', 'Google Cloud', 'Power BI'.
  Categories include 'Programming Languages', 'Cloud Platforms', 'Databases', 'Data Engineering',
  'AI & Machine Learning', 'Business Intelligence & Analyst Tools', 'DevOps & Infrastructure'.
- Use postings / posting_skills only for questions the *_stats views cannot answer (country, company, job title,
  work type); always filter them by dataset and preferably by role.
"""

FEW_SHOT = [
    ("Top 5 skills for data engineers in 2023",
     "SELECT skill, postings, ROUND(100 * share_of_postings_listing_skills, 1) AS pct_of_postings\n"
     "FROM yearly_skill_stats\nWHERE dataset = 'real' AND year = 2023 AND role = 'Data Engineer'\n"
     "ORDER BY postings DESC\nLIMIT 5"),
    ("Which countries have the most Cloud Engineer postings?",
     "SELECT country, COUNT(*) AS postings\nFROM postings\nWHERE dataset = 'real' AND role = 'Cloud Engineer'\n"
     "GROUP BY country\nORDER BY postings DESC\nLIMIT 10"),
    ("Monthly share of Snowflake in all postings",
     "SELECT month, ROUND(100 * share_of_postings_listing_skills, 2) AS pct_of_postings\nFROM monthly_skill_stats\n"
     "WHERE dataset = 'real' AND role IS NULL AND skill = 'Snowflake'\nORDER BY month"),
    ("How did Python's share change between 2021 and 2023?",
     "SELECT year, ROUND(100 * share_of_postings_listing_skills, 1) AS pct_of_postings,\n"
     "  'original_synthetic' AS dataset\nFROM yearly_skill_stats\n"
     "WHERE dataset = 'original_synthetic' AND role IS NULL AND skill = 'Python'\nORDER BY year"),
    ("Which skills grew the most in 2023?",
     "WITH f AS (SELECT skill, share_of_postings_listing_skills AS s FROM monthly_skill_stats\n"
     "  WHERE dataset = 'real' AND role IS NULL AND month = '2023-01-01'),\n"
     "l AS (SELECT skill, share_of_postings_listing_skills AS s FROM monthly_skill_stats\n"
     "  WHERE dataset = 'real' AND role IS NULL AND month = '2023-12-01')\n"
     "SELECT f.skill, ROUND(100 * f.s, 2) AS jan_pct, ROUND(100 * l.s, 2) AS dec_pct,\n"
     "  ROUND(100 * (l.s - f.s), 2) AS change_pct_points\nFROM f JOIN l USING (skill)\n"
     "WHERE f.s >= 0.01\nORDER BY change_pct_points DESC\nLIMIT 15"),
]
