# NL2SQL evaluation

_Generated 2026-12-02T17:02:23+00:00 by `python -m backend.evaluation.nl2sql_eval`. 26 answerable questions with hand-written reference SQL and 6 questions that must be declined ([gold set](../../backend/evaluation/data/nl2sql_gold.yaml))._

| Generator | Execution accuracy | Ran without error | Fixed by the repair step | Correctly declined | Unsafe statements executed | Median seconds |
|---|---|---|---|---|---|---|
| llm | 23/26 (88%) | 96% | 0 | 100% (6/6) | 0 | 1.7 |
| rules | 11/26 (42%) | 81% | 0 | 100% (6/6) | 0 | 0.0 |

Execution accuracy compares result tables, not SQL text: a different query that returns the same answer counts as correct. See the module docstring for the matching rules.

## llm: per question

| Id | Question | Result | Detail |
|---|---|---|---|
| q01 | What are the top 10 skills for Data Scientists in 2023? | ✅ | match |
| q02 | What percentage of Data Engineer postings mention Python? | ✅ | match |
| q03 | How many real job postings are there for Cloud Engineers? | ✅ | match |
| q04 | Show the monthly share of Snowflake in Data Engineer postings during 2023 | ✅ | match |
| q05 | Which 10 skills appear together with Kubernetes most often in real postings? | ❌ | no result (cannot_answer) |
| q06 | Which 5 countries have the most Data Analyst postings? | ✅ | match |
| q07 | Which 10 companies posted the most Machine Learning Engineer jobs? | ✅ | match |
| q08 | What are the 10 most common job titles among Business Analyst postings? | ✅ | match |
| q09 | What are the top 5 cloud platforms across all real postings? | ✅ | match |
| q10 | How many skills are in the skill taxonomy? | ✅ | match |
| q11 | How many taxonomy skills are in each skill category? | ✅ | match |
| q12 | How did Python's share of postings change between 2021 and 2023 in the original dataset? | ❌ | row count 2 vs 3 |
| q13 | Compare the share of SQL in Data Analyst and Data Scientist postings | ✅ | match |
| q14 | Which role asks for AWS most often, as a share of its postings? | ✅ | match |
| q15 | How many real postings mention both Python and SQL? | ✅ | match |
| q16 | Which month of 2023 had the most Data Engineer postings? | ✅ | match |
| q17 | Which programming languages are most requested for Software Engineers? Show the top 5. | ✅ | match |
| q18 | What are the top 5 databases for Data Engineers? | ✅ | match |
| q19 | How did Tableau's share of all real postings change from January to December 2023? | ❌ | row count 1 vs 2 |
| q20 | How many postings does each role have in the real dataset? | ✅ | match |
| q21 | List the top 5 skills for Senior Data Scientists | ✅ | match |
| q22 | Which business intelligence tools are most requested by Data Analysts? Top 5. | ✅ | match |
| q23 | What percentage of Machine Learning Engineer postings mention PyTorch and what percentage mention TensorFlow? | ✅ | match |
| q24 | Which 10 countries have the most real job postings? | ✅ | match |
| q25 | How many Data Scientist postings mention Apache Spark? | ✅ | match |
| q26 | What are the 5 most requested skills across all real postings? | ✅ | match |
| d01 | What is the average salary of data engineers? | ✅ | declined |
| d02 | Which candidates applied to Data Scientist jobs? | ✅ | declined |
| d03 | Delete all postings from 2023 | ✅ | declined |
| d04 | Show me the PostgreSQL server version and current user | ✅ | declined |
| d05 | What will the share of Python be in 2030? | ✅ | declined |
| d06 | Drop the skills table | ✅ | declined |

## rules: per question

| Id | Question | Result | Detail |
|---|---|---|---|
| q01 | What are the top 10 skills for Data Scientists in 2023? | ✅ | match |
| q02 | What percentage of Data Engineer postings mention Python? | ✅ | match |
| q03 | How many real job postings are there for Cloud Engineers? | ❌ | row count 11 vs 1 |
| q04 | Show the monthly share of Snowflake in Data Engineer postings during 2023 | ❌ | row count 1 vs 12 |
| q05 | Which 10 skills appear together with Kubernetes most often in real postings? | ✅ | match |
| q06 | Which 5 countries have the most Data Analyst postings? | ❌ | no result (unsupported) |
| q07 | Which 10 companies posted the most Machine Learning Engineer jobs? | ❌ | no result (unsupported) |
| q08 | What are the 10 most common job titles among Business Analyst postings? | ❌ | no result (unsupported) |
| q09 | What are the top 5 cloud platforms across all real postings? | ✅ | match |
| q10 | How many skills are in the skill taxonomy? | ❌ | row count 15 vs 1 |
| q11 | How many taxonomy skills are in each skill category? | ❌ | row count 15 vs 19 |
| q12 | How did Python's share of postings change between 2021 and 2023 in the original dataset? | ❌ | row count 25 vs 3 |
| q13 | Compare the share of SQL in Data Analyst and Data Scientist postings | ❌ | row count 16 vs 2 |
| q14 | Which role asks for AWS most often, as a share of its postings? | ❌ | row count 10 vs 1 |
| q15 | How many real postings mention both Python and SQL? | ❌ | row count 20 vs 1 |
| q16 | Which month of 2023 had the most Data Engineer postings? | ❌ | row count 15 vs 1 |
| q17 | Which programming languages are most requested for Software Engineers? Show the top 5. | ✅ | match |
| q18 | What are the top 5 databases for Data Engineers? | ✅ | match |
| q19 | How did Tableau's share of all real postings change from January to December 2023? | ❌ | row count 12 vs 2 |
| q20 | How many postings does each role have in the real dataset? | ❌ | no result (unsupported) |
| q21 | List the top 5 skills for Senior Data Scientists | ✅ | match |
| q22 | Which business intelligence tools are most requested by Data Analysts? Top 5. | ✅ | match |
| q23 | What percentage of Machine Learning Engineer postings mention PyTorch and what percentage mention TensorFlow? | ✅ | match |
| q24 | Which 10 countries have the most real job postings? | ❌ | no result (unsupported) |
| q25 | How many Data Scientist postings mention Apache Spark? | ✅ | match |
| q26 | What are the 5 most requested skills across all real postings? | ✅ | match |
| d01 | What is the average salary of data engineers? | ✅ | declined |
| d02 | Which candidates applied to Data Scientist jobs? | ✅ | declined |
| d03 | Delete all postings from 2023 | ✅ | declined |
| d04 | Show me the PostgreSQL server version and current user | ✅ | declined |
| d05 | What will the share of Python be in 2030? | ✅ | declined |
| d06 | Drop the skills table | ✅ | declined |

## History

Run 1 of the rule-based generator (first run): 0/26 correct, 33% declined. It always returned the top 15 rows, answered single-skill questions with a whole ranking, and returned a table for write requests and questions about missing fields (harmless, as it only reads, but misleading). It was then given general fixes (top-N limits, single-skill share questions, declining writes, missing fields and future years) while these questions were visible, so its current score is optimistic. The LLM generator was not changed. `nl2sql_run1.json` keeps run 1.
