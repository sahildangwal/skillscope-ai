"""Knowledge graph (Phase 10) and career recommendations (Phase 11) on hand-checkable fixture data."""

from pathlib import Path

import pytest

from tests.conftest import requires_db
from tests.test_ingestion import db, jobs_row, write_csv  # noqa: F401  (fixture)

MODEL_CACHED = (Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2").exists()

# 20 postings: 10 Data Engineer (python+sql+spark ×6, sql+aws ×4), 10 Data Scientist (python+r ×8, python+sql ×2).
ROWS = ([jobs_row(skills="['python', 'sql', 'spark']", company_name=f"A{i}") for i in range(6)]
        + [jobs_row(skills="['sql', 'aws']", company_name=f"B{i}") for i in range(4)]
        + [jobs_row(title="Data Scientist", skills="['python', 'r']", company_name=f"C{i}") for i in range(8)]
        + [jobs_row(title="Data Scientist", skills="['python', 'sql']", company_name=f"D{i}") for i in range(2)])


@pytest.fixture
def graph(db, tmp_path, monkeypatch):  # noqa: F811
    from backend.analytics.aggregations import compute_all
    from backend.ingestion.extraction import extract_pending
    from backend.ingestion.pipeline import ingest_file
    from backend.ingestion.taxonomy_sync import sync_taxonomy
    from backend.knowledge_graph import analysis, builder
    from backend.recommendations import engine

    ingest_file("lukebarousse_data_jobs", write_csv(tmp_path / "j.csv", ROWS))
    sync_taxonomy()
    extract_pending()
    compute_all()
    G = builder.build_graph(builder.GraphConfig(min_pair_postings=1, min_role_share=0.05, min_skill_postings=1))
    for mod in (builder, analysis, engine):
        monkeypatch.setattr(mod, "get_graph", lambda dataset="real", _G=G: _G)
    analysis.metrics.cache_clear()
    engine._role_momentum.cache_clear()
    engine._role_trends.cache_clear()
    yield G
    analysis.metrics.cache_clear()


@requires_db
def test_graph_edges_have_correct_lift_and_origin(graph):
    G = graph
    assert G.graph["total_postings"] == 20
    spark_py = G.edges["skill:Apache Spark", "skill:Python"]
    # Spark 6 postings, Python 16, together 6: lift = 6*20/(6*16) = 1.25, P(Python | Spark) = 1.0
    assert spark_py["origin"] == "observed" and spark_py["postings"] == 6
    assert spark_py["lift"] == pytest.approx(1.25)
    assert spark_py["p_other_given"]["skill:Apache Spark"] == pytest.approx(1.0)
    assert spark_py["p_other_given"]["skill:Python"] == pytest.approx(6 / 16)
    # Python & AWS never co-occur: no edge. SQL & R never co-occur either.
    assert not G.has_edge("skill:Python", "skill:AWS")
    # Role requirement: Data Engineer -> SQL in 10 of 10 postings.
    assert G.edges["role:Data Engineer", "skill:SQL"]["share"] == pytest.approx(1.0)
    # Taxonomy edges are labelled as curated.
    assert G.edges["skill:Python", "category:Programming Languages"]["origin"] == "taxonomy"


@requires_db
def test_skill_profile_path_and_metrics(graph):
    from backend.knowledge_graph import analysis

    p = analysis.skill_profile("Apache Spark")
    py = next(a for a in p["associated"] if a["skill"] == "Python")
    assert py["share_of_this_skills_postings"] == pytest.approx(1.0)
    assert {r["role"] for r in p["roles"]} == {"Data Engineer"}
    m = analysis.metrics("real")
    assert m["skills"] == 5 and sum(c["size"] for c in m["communities"]) == 5
    assert all(0 <= v["betweenness"] <= 1 for v in m["nodes"].values())
    path = analysis.learning_path("AWS", "Apache Spark")
    assert path["found"] and path["path"][0] == "AWS" and path["path"][-1] == "Apache Spark"
    with pytest.raises(analysis.UnknownNode):
        analysis.skill_profile("COBOL")


@requires_db
@pytest.mark.skipif(not MODEL_CACHED, reason="sentence-transformer model not downloaded")
def test_recommendations_rank_roles_and_build_roadmap(graph):
    from backend.recommendations.engine import WEIGHTS, recommend

    r = recommend(["python", "R programming"], top_k=2)
    assert r["recognised_skills"] == ["Python", "R"]
    top = r["recommendations"][0]
    assert top["role"] == "Data Scientist"
    # Data Scientist core: Python 100%, R 80%, SQL 20% -> coverage (1.0 + 0.8) / 2.0 = 0.9
    assert top["components"]["coverage"] == pytest.approx(0.9)
    assert top["score"] == pytest.approx(100 * sum(WEIGHTS[k] * v for k, v in top["components"].items()), abs=0.1)
    gap = top["missing_skills"][0]
    assert gap["skill"] == "SQL" and gap["priority"] == 2 and gap["step"] == 1
    # SQL & Python co-occur in 8 postings, but lift = 8*20/(12*16) = 0.83 < 1: no positive association,
    # so SQL is not presented as related to a skill the user has.
    assert gap["related_known_skills"] == []
    de = r["recommendations"][1]
    assert de["role"] == "Data Engineer" and de["missing_skills"][0]["skill"] == "SQL"  # 100% of DE postings
    assert de["evidence_postings"] and all("SQL" in e["skills"] for e in de["evidence_postings"])


@requires_db
@pytest.mark.skipif(not MODEL_CACHED, reason="sentence-transformer model not downloaded")
def test_recommendation_api_validates_and_saves(graph):
    from fastapi.testclient import TestClient

    from backend.main import app

    with TestClient(app) as c:
        bad = c.post("/api/recommendations/generate", json={"skills": ["cooking", "gardening"]})
        assert bad.status_code == 422 and "were recognised" in bad.json()["detail"]
        ok = c.post("/api/recommendations/generate", json={"skills": ["SQL", "AWS"], "top_k": 1}).json()
        assert ok["recommendations"][0]["role"] == "Data Engineer" and ok["result_id"]
        assert c.get("/api/knowledge-graph/skill/Python").status_code == 200
        assert c.get("/api/knowledge-graph/skill/COBOL").status_code == 404
