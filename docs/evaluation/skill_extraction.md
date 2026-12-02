# Skill extraction evaluation

_Generated 2026-12-02T06:46:04+00:00 by `python -m backend.evaluation.nlp_evaluation`. All numbers below are measured; nothing is estimated._

> **Gold standard status: `pending_human_review`.** Labels were drafted by the AI assistant that also built the taxonomy and extractor, which can bias results upwards. They need human review before these numbers are quoted as final.

## Setup

* Corpus: the 79 distinct role texts of the original project's IT subset (Kaggle Job Description Dataset).
* Split: 41 dev / 38 test documents (deterministic: `sha256(role) % 5 < 2` → test).
* Gold labels (skills field / full text): dev 251 / 289, test 217 / 260.
* Taxonomy: 403 skills, 19 categories, 914 aliases. Taxonomy changes were made from dev examples only; 8 test labels are not in the taxonomy and count as misses: Benchmarking, Conversion Rate Optimization, Database Integration, IT Asset Management, Metadata Management, SEO, Shopping Cart Integration, Test Environment Management.
* Semantic layer: `sentence-transformers/all-MiniLM-L6-v2`, threshold **0.95** chosen by F1 on the dev split (full text).
* Metrics: micro-averaged over (document, skill) pairs. Baseline outputs are mapped through the taxonomy (a generous advantage); strings that map to no skill count as false positives, because the original analysis counted them as skills.

## Results: `skills` field only (what the original notebook analysed)

### Test split (held out)

| System | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Original: comma split (notebook cell 21) | 0.241 | 0.092 | 0.133 | 20 | 63 | 197 |
| Original: TF-IDF unigram terms (cells 24–27) | 0.172 | 0.406 | 0.241 | 88 | 424 | 129 |
| Hybrid: rules only | 0.995 | 0.903 | 0.947 | 196 | 1 | 21 |
| Hybrid: rules + context | 0.995 | 0.940 | 0.967 | 204 | 1 | 13 |
| Hybrid: rules + context + semantic | 0.995 | 0.940 | 0.967 | 204 | 1 | 13 |

### Dev split

| System | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Original: comma split (notebook cell 21) | 0.257 | 0.108 | 0.152 | 27 | 78 | 224 |
| Original: TF-IDF unigram terms (cells 24–27) | 0.211 | 0.482 | 0.293 | 121 | 453 | 130 |
| Hybrid: rules only | 0.996 | 0.944 | 0.969 | 237 | 1 | 14 |
| Hybrid: rules + context | 0.996 | 0.992 | 0.994 | 249 | 1 | 2 |
| Hybrid: rules + context + semantic | 0.996 | 0.992 | 0.994 | 249 | 1 | 2 |

## Results: full text (skills + description + responsibilities)

The original method cannot read these fields, so only hybrid variants are shown.

### Test split (held out)

| System | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Hybrid: rules only | 0.954 | 0.877 | 0.914 | 228 | 11 | 32 |
| Hybrid: rules + context | 0.956 | 0.911 | 0.933 | 237 | 11 | 23 |
| Hybrid: rules + context + semantic | 0.956 | 0.911 | 0.933 | 237 | 11 | 23 |

### Dev split

| System | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Hybrid: rules only | 0.961 | 0.945 | 0.953 | 273 | 11 | 16 |
| Hybrid: rules + context | 0.963 | 0.986 | 0.974 | 285 | 11 | 4 |
| Hybrid: rules + context + semantic | 0.963 | 0.986 | 0.974 | 285 | 11 | 4 |

## Semantic threshold tuning (dev, full text)

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.5 | 0.634 | 0.997 | 0.775 |
| 0.525 | 0.661 | 0.997 | 0.794 |
| 0.55 | 0.676 | 0.997 | 0.806 |
| 0.575 | 0.689 | 0.997 | 0.815 |
| 0.6 | 0.706 | 0.997 | 0.826 |
| 0.625 | 0.727 | 0.997 | 0.841 |
| 0.65 | 0.753 | 0.993 | 0.857 |
| 0.675 | 0.769 | 0.990 | 0.865 |
| 0.7 | 0.792 | 0.990 | 0.880 |
| 0.725 | 0.872 | 0.990 | 0.927 |
| 0.75 | 0.872 | 0.990 | 0.927 |
| 0.775 | 0.883 | 0.990 | 0.933 |
| 0.8 | 0.914 | 0.990 | 0.950 |
| 0.825 | 0.953 | 0.990 | 0.971 |
| 0.85 | 0.960 | 0.990 | 0.974 |
| 0.875 | 0.960 | 0.986 | 0.973 |
| 0.9 | 0.963 | 0.986 | 0.974 |
| 0.925 | 0.963 | 0.986 | 0.974 |
| 0.95 | 0.963 | 0.986 | 0.974 |

## Test-split recall by category (final system, full text)

| Category | Gold labels | Found | Recall |
|---|---|---|---|
| Networking & Systems Administration | 33 | 32 | 0.970 |
| Cybersecurity | 30 | 28 | 0.933 |
| UX/UI Design | 28 | 28 | 1.000 |
| Web Development | 27 | 26 | 0.963 |
| DevOps & Infrastructure | 21 | 20 | 0.952 |
| Software Testing & QA | 21 | 19 | 0.905 |
| Programming Languages | 19 | 19 | 1.000 |
| Databases | 15 | 13 | 0.867 |
| Software Engineering Practices | 15 | 15 | 1.000 |
| (not in taxonomy) | 10 | 0 | 0.000 |
| Data Engineering | 9 | 9 | 1.000 |
| Business Analysis | 8 | 6 | 0.750 |
| Cloud Platforms | 8 | 8 | 1.000 |
| Data Science & Analytics | 7 | 6 | 0.857 |
| AI & Machine Learning | 4 | 3 | 0.750 |
| Operating Systems | 3 | 3 | 1.000 |
| Business Intelligence & Analyst Tools | 1 | 1 | 1.000 |
| Governance & Compliance | 1 | 1 | 1.000 |

## Semantic-layer matches on the test split

None at the chosen threshold.

## Evaluation history

The test split has been scored twice. **Run 1** used the first complete version of the taxonomy and extractor. Between runs, changes were made **only to fix error patterns observed on the dev split**: compound aliases that hid a second skill (now rejected by a taxonomy validation rule), over-generic single-word aliases ('accessibility', 'compliance', 'reporting', 'frontend', 'backend'), verb forms ('troubleshoot', 'debug'), an exact-case form for 'IT support', and two dev gold labels where the written guidelines had not been applied. Because run 1 test errors were also seen, run 2 test figures may be slightly optimistic; run 1 is the strictest held-out estimate.

| Run | Scope | System | Test P | Test R | Test F1 |
|---|---|---|---|---|---|
| 1 | skills field only | Original: comma split (notebook cell 21) | 0.241 | 0.092 | 0.133 |
| 1 | skills field only | Original: TF-IDF unigram terms (cells 24–27) | 0.172 | 0.406 | 0.241 |
| 1 | skills field only | Hybrid: rules + context | 0.990 | 0.931 | 0.960 |
| 1 | full text | Hybrid: rules + context | 0.928 | 0.892 | 0.910 |
| 1 | full text | Hybrid: rules + context + semantic | 0.914 | 0.900 | 0.907 |
| 2 (current) | skills field only | Original: comma split (notebook cell 21) | 0.241 | 0.092 | 0.133 |
| 2 (current) | skills field only | Original: TF-IDF unigram terms (cells 24–27) | 0.172 | 0.406 | 0.241 |
| 2 (current) | skills field only | Hybrid: rules + context | 0.995 | 0.940 | 0.967 |
| 2 (current) | full text | Hybrid: rules + context | 0.956 | 0.911 | 0.933 |
| 2 (current) | full text | Hybrid: rules + context + semantic | 0.956 | 0.911 | 0.933 |

## Test-split errors (final system, full text)

**False positives (11):** Full-Stack Developer → UI Design; IT Business Analyst → Technical Documentation; Infrastructure Manager → Scalability; Java Backend Developer → Scalability; Java Web Application Developer → UI Design; Java Web Application Developer → UX Design; Network Engineer → Network Performance Analysis; Performance Testing Specialist → Scalability; QA Tester → Quality Assurance; Usability Analyst → Test Planning; Usability Analyst → UI Design

**False negatives (23):** Big Data Engineer → Data Analysis; Content Writer → SEO; Data Business Analyst → Metadata Management; Database Developer → Backup and Recovery; Desktop Support Technician → IT Asset Management; E-commerce Web Designer → Conversion Rate Optimization; E-commerce Web Designer → Shopping Cart Integration; Frontend Web Designer → Web Performance Optimization; Full-Stack Developer → Database Design; Full-Stack Developer → Database Integration; IT Analyst → Requirements Gathering; IT Systems Administrator → Monitoring; Java Backend Developer → Database Integration; Java Web Application Developer → Database Integration; Machine Learning Engineer → Model Deployment; Network Engineer → Cisco Certification; Performance Testing Specialist → Benchmarking; Quality Assurance Analyst → Manual Testing; Quality Assurance Analyst → Test Automation; Security Consultant → Cybersecurity; Security Consultant → Vulnerability Assessment; Solution Architect → Requirements Gathering; Test Automation Engineer → Test Environment Management
