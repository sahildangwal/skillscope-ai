"""Analytics layer: statistics unit tests and API tests on small fixture data."""

import numpy as np
import pytest
from scipy.stats import chi2

from backend.analytics.queries import benjamini_hochberg, cochran_armitage
from tests.conftest import requires_db
from tests.test_ingestion import db, jobs_row, kaggle_row, write_csv  # noqa: F401  (fixture)


# ---------------------------------------------------------------------------- statistics


def test_cochran_armitage_matches_known_example():
    # By hand: p = 60/300 = 0.2; T = sum t (x - n p) = 0(-10) + 1(0) + 2(10) = 20;
    # Var = p(1-p) [sum n t^2 - (sum n t)^2 / N] = 0.16 (500 - 300) = 32; z^2 = 400/32 = 12.5.
    z, p = cochran_armitage(np.array([10, 20, 30.]), np.array([100, 100, 100.]))
    assert z > 0 and z ** 2 == pytest.approx(12.5)
    assert p == pytest.approx(chi2.sf(z ** 2, 1), rel=1e-6)


def test_cochran_armitage_no_trend_and_direction():
    z, p = cochran_armitage(np.array([20, 20, 20.]), np.array([100, 100, 100.]))
    assert z == pytest.approx(0) and p == pytest.approx(1)
    z, _ = cochran_armitage(np.array([30, 20, 10.]), np.array([100, 100, 100.]))
    assert z < 0
    assert cochran_armitage(np.zeros(3), np.zeros(3)) == (0.0, 1.0)


def test_benjamini_hochberg():
    # Ranked p: 0.01, 0.03, 0.04, 0.5 -> p*m/rank = 0.04, 0.06, 0.0533, 0.5 -> running min from the top
    # gives 0.04, 0.0533, 0.0533, 0.5, mapped back to the input order.
    q = benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.5]))
    np.testing.assert_allclose(q, [0.04, 0.16 / 3, 0.16 / 3, 0.5])
    assert (q >= np.array([0.01, 0.04, 0.03, 0.5])).all()


# ---------------------------------------------------------------------------- API on fixture data


@pytest.fixture
def client(db, tmp_path):  # noqa: F811
    from fastapi.testclient import TestClient

    from backend.analytics.aggregations import compute_all
    from backend.analytics.queries import source_id
    from backend.api.cache import clear_all
    from backend.ingestion.extraction import extract_pending
    from backend.ingestion.pipeline import ingest_file
    from backend.ingestion.taxonomy_sync import sync_taxonomy
    from backend.main import app

    rows = []
    for m in range(1, 7):  # Python rises from 1/4 to 4/4 postings; SQL in every posting
        for i in range(4):
            skills = "['python', 'sql']" if i < m * 4 // 6 + (m == 6) else "['sql']"
            rows.append(jobs_row(skills=skills, company_name=f"C{m}{i}",
                                 job_posted_date=f"2023-0{m}-1{i} 10:00:00"))
    rows.append(jobs_row(title="Data Scientist", skills=None, company_name="NoSkills"))
    ingest_file("lukebarousse_data_jobs", write_csv(tmp_path / "j.csv", rows))
    ingest_file("kaggle_job_descriptions", write_csv(tmp_path / "k.csv", [kaggle_row("1"), kaggle_row("2")]))
    sync_taxonomy()
    extract_pending()
    compute_all()
    clear_all()
    source_id.cache_clear()
    with TestClient(app) as c:
        yield c


@requires_db
def test_overview_skills_and_denominators(client):
    s = "lukebarousse_data_jobs"
    ov = client.get("/api/analytics/overview", params={"source": s}).json()
    assert ov["postings"] == 25 and ov["postings_with_skills"] == 24 and ov["distinct_skills"] == 2
    top = client.get("/api/analytics/skills", params={"source": s}).json()
    sql = next(x for x in top["skills"] if x["skill"] == "SQL")
    assert sql["postings"] == 24 and sql["share"] == pytest.approx(24 / 25)
    top_listed = client.get("/api/analytics/skills", params={"source": s, "skills_listed_only": True}).json()
    assert next(x for x in top_listed["skills"] if x["skill"] == "SQL")["share"] == pytest.approx(1.0)


@requires_db
def test_trends_and_trend_tests(client):
    s = "lukebarousse_data_jobs"
    tr = client.get("/api/analytics/trends", params={"source": s, "skills": ["Python"]}).json()
    shares = [r["share"] for r in sorted(tr["series"], key=lambda r: r["month"])]
    assert shares == sorted(shares) and shares[-1] == pytest.approx(1.0)
    tt = client.get("/api/analytics/trend-tests", params={"source": s, "min_postings": 10}).json()
    by = {r["skill"]: r for r in tt["skills"]}
    assert by["Python"]["relative_change"] > 0 and by["Python"]["z"] > 0
    assert by["SQL"]["status"] == "stable"


@requires_db
def test_roles_combinations_compare_and_validation(client):
    s = "lukebarousse_data_jobs"
    roles = client.get("/api/analytics/roles", params={"source": s}).json()["roles"]
    assert {r["role"] for r in roles} == {"Data Engineer", "Data Scientist"}
    combo = client.get("/api/analytics/combinations", params={"source": s, "min_postings": 1}).json()
    pair = combo["pairs"][0]
    assert {pair["skill_a"], pair["skill_b"]} == {"Python", "SQL"}
    # lift = P(both) / (P(Python) P(SQL)) on postings: (n_py/25) / ((n_py/25) * (24/25)) = 25/24
    assert pair["lift"] == pytest.approx(25 / 24)
    cmp = client.get("/api/analytics/compare-roles",
                     params={"source": s, "roles": ["Data Engineer", "Data Scientist"]}).json()
    assert any(r["skill"] == "SQL" and r["Data Scientist"] == 0.0 for r in cmp["skills"])
    assert client.get("/api/analytics/overview", params={"source": "nope"}).status_code == 404
    assert client.get("/api/analytics/overview",
                      params={"source": s, "date_from": "2023-05-01", "date_to": "2023-01-01"}).status_code == 422


@requires_db
def test_evidence_and_evaluation_endpoints(client):
    rows = client.get("/api/evidence/postings",
                      params={"source": "lukebarousse_data_jobs", "skill": "Python", "limit": 5}).json()
    assert rows["postings"] and all("Python" in r["skills"] for r in rows["postings"])
    doc = client.get(f"/api/evidence/documents/{rows['postings'][0]['document_id']}").json()
    assert {s["method"] for s in doc["skills"]} == {"source"}
    assert client.get("/api/evidence/documents/999999").status_code == 404
    ev = client.get("/api/evaluation/metrics").json()
    assert ev["skill_extraction"]["status"] == "measured"
    for key in ("retrieval", "nl2sql", "assistant", "recommendations", "forecasting"):
        assert ev[key]["status"] in ("measured", "not_evaluated")
        if ev[key]["status"] == "not_evaluated":
            assert ev[key]["planned"].startswith("Run: python -m")
    # Search needs built indexes; in the isolated test data dir there are none.
    assert client.get("/api/search", params={"query": "python"}).status_code == 503
