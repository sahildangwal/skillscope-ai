"""Resume analyser: parsing, privacy, upload safety, analysis and API."""

import datetime as dt
import io
import zipfile
from pathlib import Path

import pytest

from backend.resume_analyzer.parser import (ResumeError, extract_text, parse_experience, parse_resume, redact,
                                            split_sections)
from tests.conftest import requires_db
from tests.test_graph_recommendations import MODEL_CACHED, ROWS  # noqa: F401
from tests.test_ingestion import db, write_csv  # noqa: F401  (fixture)

FIX = Path(__file__).parent / "fixtures"
MB = 1024 * 1024


@pytest.mark.parametrize("name", ["resume_example.pdf", "resume_example.docx"])
def test_pdf_and_docx_parse_to_the_same_structure(name):
    p = parse_resume(name, (FIX / name).read_bytes(), 10 * MB)
    assert {"summary", "skills", "experience", "education", "projects", "certifications"} <= set(p.sections)
    assert [(r.header, r.start) for r in p.roles] == [("Data Analyst, Acme Retail", dt.date(2021, 1, 1)),
                                                     ("Junior Analyst, Beta Bank", dt.date(2019, 6, 1))]
    assert p.education[0]["level"] == "Bachelor's" and p.education[0]["year"] == 2019
    assert {c["implies_skill"] for c in p.certifications} == {"AWS", "Tableau"}
    assert len(p.projects) == 2


def test_experience_merges_overlaps_and_handles_present():
    lines = ["Engineer, A  Jan 2020 - Dec 2021", "Contractor, B  2021 - 2022", "Lead, C  Mar 2022 - Present"]
    roles, years = parse_experience(lines, today=dt.date(2023, 2, 1))
    assert len(roles) == 3
    # "2021 - 2022" ends Dec 2022, so all three overlap: Jan 2020 .. Feb 2023 = 38 months
    assert years == pytest.approx(round(38 / 12, 1))


def test_redaction_masks_contact_details_but_keeps_year_ranges():
    out = redact("alex@mail.test, +44 7700 900123, linkedin.com/in/alex, worked 2019 - 2021")
    assert "alex@" not in out and "7700" not in out and "linkedin" not in out
    assert "2019 - 2021" in out


def test_sections_detected_by_headings():
    s = split_sections("Jane\nTECHNICAL SKILLS\nPython, SQL\nWork Experience\nAnalyst 2020 - 2021")
    assert s["skills"] == ["Python, SQL"] and s["experience"] == ["Analyst 2020 - 2021"]


@pytest.mark.parametrize("name, data, msg", [
    ("cv.pdf", b"", "empty"),
    ("cv.pdf", b"hello world, not a pdf at all" * 3, "not a PDF"),
    ("cv.docx", b"%PDF-1.4 fake", "name does not end in .pdf"),
    ("cv.pdf", b"%PDF-" + b"x" * (2 * MB), "larger than"),
    ("cv.pdf", b"%PDF-1.4\nnot really a pdf", "could not be read"),
])
def test_bad_uploads_are_rejected(name, data, msg):
    with pytest.raises(ResumeError, match=msg):
        extract_text(name, data, max_bytes=1 * MB)


def test_docx_zip_bomb_is_rejected():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", "<w:document>" + "a" * (25 * MB) + "</w:document>")
    data = buf.getvalue()
    assert len(data) < 1 * MB  # compresses very well
    with pytest.raises(ResumeError, match="unreasonable size"):
        extract_text("bomb.docx", data, max_bytes=5 * MB)


# ---------------------------------------------------------------------------- analysis (database + model)


@pytest.fixture
def graph(db, tmp_path, monkeypatch):  # noqa: F811
    from backend.analytics.aggregations import compute_all
    from backend.ingestion.extraction import extract_pending
    from backend.ingestion.pipeline import ingest_file
    from backend.ingestion.taxonomy_sync import sync_taxonomy
    from backend.knowledge_graph import analysis, builder
    from backend.recommendations import engine
    from backend.resume_analyzer import analyzer

    ingest_file("lukebarousse_data_jobs", write_csv(tmp_path / "j.csv", ROWS))
    sync_taxonomy()
    extract_pending()
    compute_all()
    G = builder.build_graph(builder.GraphConfig(min_pair_postings=1, min_role_share=0.05, min_skill_postings=1))
    for mod in (builder, analysis, engine, analyzer):
        monkeypatch.setattr(mod, "get_graph", lambda dataset="real", _G=G: _G)
    monkeypatch.setattr("backend.api.routes.resume.get_graph", lambda dataset="real", _G=G: _G)
    engine._role_trends.cache_clear()
    yield G


@requires_db
@pytest.mark.skipif(not MODEL_CACHED, reason="sentence-transformer model not downloaded")
def test_readiness_and_gaps_for_data_engineer(graph):
    from backend.resume_analyzer.analyzer import WEIGHTS, analyse

    p = parse_resume("r.pdf", (FIX / "resume_example.pdf").read_bytes(), 10 * MB)
    r = analyse(p, "Data Engineer")
    # Fixture Data Engineer core: SQL 100%, Python 60%, Apache Spark 60%, AWS 40% (all essential).
    # The resume has SQL, Python and AWS (via certification), not Spark.
    comp = r["readiness"]["components"]
    assert comp["essential"] == pytest.approx(0.75)
    assert comp["coverage"] == pytest.approx((1.0 + 0.6 + 0.4) / 2.6, abs=1e-3)
    assert r["readiness"]["score"] == pytest.approx(100 * sum(WEIGHTS[k] * v for k, v in comp.items()), abs=0.1)
    assert [g["skill"] for g in r["gaps"]] == ["Apache Spark"] and r["gaps"][0]["priority"] == 1
    assert "certifications" in next(s for s in r["skills"] if s["skill"] == "AWS")["sections"]
    blob = str(r)
    assert "alex.example@" not in blob and "7700 900123" not in blob  # contact details never returned


@requires_db
@pytest.mark.skipif(not MODEL_CACHED, reason="sentence-transformer model not downloaded")
def test_resume_api_upload_and_validation(graph):
    from fastapi.testclient import TestClient

    from backend.main import app

    pdf = (FIX / "resume_example.pdf").read_bytes()
    with TestClient(app) as c:
        r = c.post("/api/resume/analyze", files={"file": ("cv.pdf", pdf, "application/pdf")},
                   data={"target_role": "Data Engineer"})
        assert r.status_code == 200 and "session_id" not in r.json()  # not saved by default
        bad = c.post("/api/resume/analyze", files={"file": ("cv.txt", b"plain text", "text/plain")},
                     data={"target_role": "Data Engineer"})
        assert bad.status_code == 415
        fake = c.post("/api/resume/analyze", files={"file": ("cv.pdf", b"not a pdf", "application/pdf")},
                      data={"target_role": "Data Engineer"})
        assert fake.status_code == 422
        role = c.post("/api/resume/analyze", files={"file": ("cv.pdf", pdf, "application/pdf")},
                      data={"target_role": "Astronaut"})
        assert role.status_code == 422
        saved = c.post("/api/resume/analyze", files={"file": ("cv.pdf", pdf, "application/pdf")},
                       data={"target_role": "Data Engineer", "save_results": "true"}).json()
    assert saved["session_id"]
    row = graph and __import__("psycopg")
    from backend.database.connection import psycopg_dsn
    with row.connect(psycopg_dsn()) as conn:
        stored = conn.execute("SELECT extracted_skills, readiness FROM resume_sessions").fetchone()
    assert "SQL" in stored[0] and "score" in stored[1]
    assert "alex" not in str(stored).lower()  # only derived data is stored
