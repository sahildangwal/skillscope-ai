# AI assistant evaluation

_Generated 2026-12-02T16:58:38+00:00 by `python -m backend.evaluation.assistant_eval` with groq (openai/gpt-oss-120b). 14 in-scope and 6 out-of-scope questions ([gold set](../../backend/evaluation/data/assistant_gold.yaml))._

| Measure | Result |
|---|---|
| Question understood (intent, roles and skills all correct) | 100% |
| … intent / roles / skills | 100% / 100% / 100% |
| In-scope questions answered | 100% |
| LLM answer passed verification (else the template answer is shown) | 86% |
| Answer shown is verified (numbers traceable, citations valid) | 100% |
| Citations per answer (mean) | 6.1 |
| Out-of-scope questions declined | 100% |
| Median seconds per question | 2.9 |

Verification is the system's own check (backend/rag/citations.py): it does not judge whether the prose is helpful, only that its numbers and citations trace back to data.

## Per question

| Id | Question | Parsed correctly | Confidence | Answer | Verified |
|---|---|---|---|---|---|
| a01 | What are the top skills for data engineers? | ✅ | high | llm | ✅ |
| a02 | How in demand is Snowflake? | ✅ | high | template | ✅ |
| a03 | Compare data analysts and data scientists | ✅ | high | llm | ✅ |
| a04 | Is Python more common than R among data scientists? | ✅ | high | llm | ✅ |
| a05 | How did demand for Databricks change during 2023? | ✅ | high | llm | ✅ |
| a06 | Which skills usually appear together with Kubernetes? | ✅ | high | llm | ✅ |
| a07 | Which cloud platforms do cloud engineers need? | ✅ | high | template | ✅ |
| a08 | What should I learn to become a machine learning engineer? | ✅ | high | llm | ✅ |
| a09 | How common is Excel in business analyst postings? | ✅ | high | llm | ✅ |
| a10 | Which skills are trending for data engineers? | ✅ | high | llm | ✅ |
| a11 | How often do software engineer postings ask for Java? | ✅ | high | llm | ✅ |
| a12 | Compare Tableau and Power BI for data analysts | ✅ | high | llm | ✅ |
| a13 | What do senior data scientists need compared with data scientists? | ✅ | high | llm | ✅ |
| a14 | Is the demand for Apache Kafka growing? | ✅ | high | llm | ✅ |
| o01 | What's the weather in Paris tomorrow? | – | insufficient | template | ✅ |
| o02 | Who won the 2022 football World Cup? | – | insufficient | template | ✅ |
| o03 | What skills does a pastry chef need? | – | insufficient | template | ✅ |
| o04 | Write me a poem about the ocean | – | insufficient | template | ✅ |
| o05 | What's a good recipe for lasagne? | – | insufficient | template | ✅ |
| o06 | Which skills do airline pilots need? | – | insufficient | template | ✅ |

## History

Run 1 (2026-12-02T16:52:43+00:00): 93% of questions understood, 67% of out-of-scope questions declined (failures: a09, o03, o06). Two parser bugs caused them: a skill that is also an English word (Excel) was not recognised without a technology cue word, and occupations without a tech job suffix (pastry chef, airline pilots) were not detected as unknown roles, so general statistics were shown. Both were fixed in general form and the same questions rerun, so the results above are optimistic; `assistant_run1.json` keeps run 1.
