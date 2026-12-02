# Resume analyser

Code: `backend/resume_analyzer/` · API: `POST /api/resume/analyze` (multipart), `GET /api/resume/roles` ·
UI: *Resume Analyser*

## Privacy and safety

| Concern | How it is handled |
|---|---|
| Storage | The file is read into memory, parsed and discarded: never written to disk. Saving is **off by default**; if enabled, only derived skills and the readiness score go to `resume_sessions`, never the file or its text. |
| Logging | Logs record only counts, the target role and the score. A test run checked the API log for resume content: none. |
| Personal data | Names, e-mail addresses, phone numbers and profile links are not extracted, and they are masked (`[email]`, `[phone]`, `[link]`) in every snippet returned. |
| LLM | Resumes are never sent to a language model. |
| File checks | Only `.pdf` and `.docx`, verified by content signature (`%PDF-`, `PK`) and matching extension. Size ≤ `SKILLSCOPE_MAX_UPLOAD_MB` (10 MB). PDFs ≤ 10 pages, encrypted PDFs rejected. DOCX files whose XML would expand beyond 20 MB are rejected (zip-bomb protection; covered by a test). |

## Parsing

PDF via `pypdf`, DOCX via `python-docx` (paragraphs and tables). Sections are found from common headings (skills,
experience, education, projects, certifications, summary).

* **Experience:** date ranges ("Jan 2021 – Present", "06/2019 – 12/2020", "2019 – 2021"). A year without a month
  means January for a start and December for an end. Overlapping jobs are merged before summing years.
* **Education:** degree level (Bachelor's, Master's, Doctorate, Diploma) and year.
* **Certifications:** patterns such as *AWS Certified …* and *CCNA*, which also imply a skill (AWS, Cisco).
* **Projects:** bullet items of the projects section.
* **Skills:** the Phase 3 hybrid extractor over every section, with the evidence line and section recorded. Terms
  in the skills section that match no alias are mapped semantically ("deep neural networks" → Deep Learning).

## Readiness score (0–100)

| Component | Weight | Definition |
|---|---|---|
| essential | 0.35 | share of the role's essential skills (≥ 30% of its postings) on the resume |
| coverage | 0.35 | importance-weighted coverage of the role's core skills (≥ 10% of postings) |
| breadth | 0.10 | share of the role's other recurring skills (5–10% of postings) on the resume |
| semantic | 0.20 | cosine similarity between the resume's skill profile and the role's skill profile |

Bands are descriptive labels for score ranges, not predictions: ≥ 75 *strong*, 55–75 *good*, 35–55 *partial*,
< 35 *early stage*. Experience, education and certifications are reported but **not scored**: the real dataset has
no experience requirements to compare against, and the synthetic dataset's are random.

**Target roles:** the real dataset's 10 roles and the original dataset's IT roles (marked synthetic). Roles from the
brief that the data lacks are mapped with a visible note: *AI Engineer → Machine Learning Engineer*;
*Backend Developer* exists only in the synthetic dataset (Software Engineer is the real alternative).

## Gaps and roadmap

Shared with Phase 11 (`recommendations.engine.build_roadmap`). Missing core skills are put in priorities by how often
the role asks for them, with reasons (share of postings, emerging or declining trend, association with a skill on
the resume) and curated project ideas for priority 1. **Stepping stones** are the intermediate skills on the
shortest association path from any resume skill to the gap (multi-source Dijkstra on the knowledge graph); they are
shown only when such a path exists. Evidence: real postings that ask for the top gap and overlap most with the
resume. "Find other roles" passes the resume's skills to Career Recommendations.

## Example (synthetic test resume, target Data Engineer)

14 skills found in 8 categories; 7.6 years of experience (2 roles); a Bachelor's degree; 2 certifications
(AWS, Tableau). Readiness **54.6, partial match**: essential 60%, coverage 46%, breadth 12%, semantic 0.82.
Priority-1 gaps: Azure (35.9% of Data Engineer postings), Apache Spark (31.8%, declining in 2023).

## Limitations

* Rule-based section and date parsing: unusual layouts (multi-column PDFs, dates in tables) can be missed. The
  profile tab shows what was found so users can check.
* Scanned or image-only PDFs have no text layer and are rejected with a clear message (no OCR).
* The score weights are a design choice; their usefulness has not been validated against outcomes.
