# Retrieval evaluation

_Generated 2026-12-02T17:03:30+00:00 by `python -m backend.evaluation.retrieval_eval`. 40 queries, binary relevance from rules written before the systems were run ([gold set](../../backend/evaluation/data/retrieval_gold.yaml))._

## All queries (40 queries)

| System | P@5 | P@10 | MRR | nDCG@10 | Recall@10 | Median ms |
|---|---|---|---|---|---|---|
| keyword | 0.710 | 0.580 | 0.835 | 0.757 | 0.790 | 29 |
| semantic | 0.755 | 0.600 | 0.950 | 0.797 | 0.805 | 56 |
| hybrid | 0.780 | 0.657 | 0.929 | 0.847 | 0.858 | 85 |
| hybrid_rerank | 0.805 | 0.702 | 0.963 | 0.884 | 0.820 | 561 |

## Real data (skill + role rules) (22 queries)

| System | P@5 | P@10 | MRR | nDCG@10 | Recall@10 | Median ms |
|---|---|---|---|---|---|---|
| keyword | 0.727 | 0.714 | 0.731 | 0.707 | – | 33 |
| semantic | 0.809 | 0.741 | 0.909 | 0.762 | – | 64 |
| hybrid | 0.855 | 0.823 | 0.894 | 0.830 | – | 102 |
| hybrid_rerank | 0.909 | 0.918 | 0.932 | 0.910 | – | 488 |

## Original data (role-family rules) (18 queries)

| System | P@5 | P@10 | MRR | nDCG@10 | Recall@10 | Median ms |
|---|---|---|---|---|---|---|
| keyword | 0.689 | 0.417 | 0.963 | 0.820 | 0.790 | 8 |
| semantic | 0.689 | 0.428 | 1.000 | 0.840 | 0.805 | 22 |
| hybrid | 0.689 | 0.456 | 0.972 | 0.868 | 0.858 | 30 |
| hybrid_rerank | 0.678 | 0.439 | 1.000 | 0.852 | 0.820 | 832 |

## Query style: keyword (9 queries)

| System | P@5 | P@10 | MRR | nDCG@10 | Recall@10 | Median ms |
|---|---|---|---|---|---|---|
| keyword | 0.911 | 0.800 | 0.944 | 0.924 | 0.875 | 30 |
| semantic | 0.689 | 0.611 | 1.000 | 0.735 | 0.625 | 57 |
| hybrid | 0.867 | 0.789 | 0.944 | 0.908 | 0.875 | 97 |
| hybrid_rerank | 0.778 | 0.778 | 0.944 | 0.875 | 0.750 | 547 |

## Query style: natural (24 queries)

| System | P@5 | P@10 | MRR | nDCG@10 | Recall@10 | Median ms |
|---|---|---|---|---|---|---|
| keyword | 0.692 | 0.529 | 0.858 | 0.773 | 0.779 | 9 |
| semantic | 0.775 | 0.562 | 0.958 | 0.841 | 0.827 | 23 |
| hybrid | 0.758 | 0.600 | 0.951 | 0.866 | 0.856 | 33 |
| hybrid_rerank | 0.800 | 0.638 | 1.000 | 0.905 | 0.828 | 742 |

## Query style: alias (7 queries)

| System | P@5 | P@10 | MRR | nDCG@10 | Recall@10 | Median ms |
|---|---|---|---|---|---|---|
| keyword | 0.514 | 0.471 | 0.619 | 0.489 | – | 34 |
| semantic | 0.771 | 0.714 | 0.857 | 0.728 | – | 65 |
| hybrid | 0.743 | 0.686 | 0.833 | 0.704 | – | 106 |
| hybrid_rerank | 0.857 | 0.829 | 0.857 | 0.822 | – | 490 |

## Paired comparison (nDCG@10, all queries)

Mean difference with a 95% bootstrap interval over queries. An interval that includes 0 means the difference is not established on this benchmark.

| Comparison | Mean difference | 95% interval |
|---|---|---|
| hybrid_rerank vs hybrid | +0.037 | [-0.012, +0.087] |
| hybrid vs keyword | +0.090 | [+0.042, +0.145] |
| hybrid vs semantic | +0.050 | [-0.014, +0.115] |
| hybrid_rerank vs keyword | +0.126 | [+0.055, +0.203] |
| hybrid_rerank vs semantic | +0.087 | [+0.016, +0.158] |

<details><summary>Per query (nDCG@10)</summary>

| Id | Style | Query | Relevant in corpus | keyword | semantic | hybrid | hybrid_rerank |
|---|---|---|---|---|---|---|---|
| r01 | keyword | data engineer spark kafka | 9,291 | 0.87 | 0.71 | 0.85 | 0.82 |
| r02 | natural | Which data engineering jobs ask for Airflow and Snowflake? | 3,033 | 0.93 | 0.74 | 0.91 | 1.00 |
| r03 | alias | devops roles with k8s and terraform | 4,189 | 0.50 | 1.00 | 0.80 | 1.00 |
| r04 | alias | analyst jobs needing postgres | 968 | 0.00 | 0.64 | 0.33 | 0.53 |
| r05 | alias | cloud engineer GCP | 822 | 0.59 | 0.55 | 0.77 | 1.00 |
| r06 | natural | machine learning engineer positions that use PyTorch | 2,294 | 0.92 | 1.00 | 1.00 | 1.00 |
| r07 | keyword | tableau power bi data analyst | 5,612 | 0.71 | 0.93 | 0.58 | 0.86 |
| r08 | natural | data scientist roles requiring R and SAS | 3,191 | 1.00 | 0.86 | 1.00 | 1.00 |
| r09 | keyword | scala spark databricks | 3,252 | 1.00 | 1.00 | 1.00 | 1.00 |
| r10 | alias | ML engineer tensorflow and docker | 669 | 0.86 | 0.44 | 0.86 | 1.00 |
| r11 | natural | software engineering jobs that use Java and Kubernetes | 1,823 | 0.44 | 0.63 | 0.50 | 1.00 |
| r12 | keyword | business analyst excel sql | 2,940 | 1.00 | 0.69 | 0.93 | 1.00 |
| r13 | alias | redshift and aws data pipelines | 10,523 | 0.78 | 0.93 | 1.00 | 1.00 |
| r14 | natural | Show me postings that combine Go with Docker | 2,514 | 0.53 | 0.93 | 1.00 | 1.00 |
| r15 | keyword | bigquery looker | 1,841 | 1.00 | 0.72 | 1.00 | 1.00 |
| r16 | alias | sklearn pandas numpy data scientist | 1,968 | 0.00 | 0.62 | 0.38 | 0.22 |
| r17 | natural | senior data engineer jobs asking for Kafka and Cassandra | 623 | 1.00 | 0.32 | 0.86 | 1.00 |
| r18 | keyword | azure databricks pyspark | 2,913 | 0.93 | 0.80 | 1.00 | 0.60 |
| r19 | alias | MS SQL Server and SSIS ETL work | 3,889 | 0.69 | 0.91 | 0.78 | 1.00 |
| r20 | natural | cloud jobs that need Ansible and Linux | 296 | 0.78 | 1.00 | 0.93 | 1.00 |
| r21 | keyword | mongodb elasticsearch | 1,100 | 1.00 | 0.42 | 1.00 | 1.00 |
| r22 | natural | data analyst jobs that use Qlik | 2,075 | 0.00 | 0.92 | 0.78 | 1.00 |
| s01 | natural | someone who configures firewalls, monitors network intrusions and responds to security incidents | 6 | 0.89 | 0.89 | 0.89 | 0.89 |
| s02 | natural | builds and maintains ETL pipelines and data warehouses | 4 | 0.64 | 0.79 | 0.64 | 0.79 |
| s03 | natural | trains predictive models and deploys machine learning systems | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| s04 | natural | designs responsive user interfaces with HTML, CSS and JavaScript | 8 | 0.91 | 0.62 | 0.89 | 0.99 |
| s05 | natural | writes automated test scripts and checks software quality before release | 9 | 0.85 | 0.93 | 0.86 | 0.92 |
| s06 | natural | manages CI/CD pipelines, infrastructure automation and cloud deployments | 4 | 0.92 | 0.80 | 0.92 | 0.80 |
| s07 | natural | improves website rankings in search engines through keyword research | 9 | 0.93 | 1.00 | 1.00 | 1.00 |
| s08 | natural | maintains databases, tunes queries and handles backups and recovery | 6 | 0.49 | 0.53 | 0.60 | 0.63 |
| s09 | natural | builds dashboards and reports to support business decisions | 6 | 0.51 | 0.94 | 0.68 | 0.58 |
| s10 | natural | develops server-side APIs and backend services | 7 | 0.81 | 0.91 | 0.91 | 0.90 |
| s11 | natural | resolves user hardware and software problems at the help desk | 6 | 1.00 | 0.98 | 1.00 | 0.98 |
| s12 | natural | conducts user research and usability testing to improve product experience | 7 | 0.91 | 0.89 | 0.91 | 0.91 |
| s13 | natural | builds apps for iOS and Android phones | 1 | 1.00 | 1.00 | 1.00 | 1.00 |
| s14 | natural | administers servers, user accounts and operating systems for an organisation | 4 | 0.64 | 0.80 | 0.78 | 0.97 |
| s15 | natural | designs the overall technical architecture of enterprise systems | 4 | 0.80 | 0.80 | 0.83 | 0.80 |
| s16 | natural | plans IT projects, manages timelines and coordinates technical teams | 5 | 0.65 | 0.87 | 0.92 | 0.55 |
| s17 | keyword | routers switches network design | 4 | 1.00 | 0.51 | 0.98 | 0.77 |
| s18 | keyword | statistical analysis python data visualization | 4 | 0.80 | 0.83 | 0.83 | 0.83 |

</details>
