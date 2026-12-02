"""RAG assistant: fusion, verification, LLM provider (mocked HTTP), parsing and the chat API."""

import httpx
import pytest

from backend.rag.analysis import Analysis, Fact
from backend.rag.citations import verify
from backend.rag.hybrid_search import rrf_fuse
from backend.rag.llm import LLMUnavailable, OpenAICompatibleProvider, clean
from tests.conftest import requires_db
from tests.test_ingestion import db, jobs_row, write_csv  # noqa: F401  (fixture)

# ---------------------------------------------------------------------------- fusion


def test_rrf_rewards_agreement_between_methods():
    fused = rrf_fuse([("semantic", [(1, 0.9), (2, 0.8)]), ("keyword", [(2, 12.0), (3, 9.0)])], k=60)
    order = sorted(fused.values(), key=lambda c: -c.rrf)
    assert order[0].passage_id == 2  # found by both methods
    assert order[0].found_by == {"semantic", "keyword"}
    assert order[0].rrf == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].semantic == 0.9 and fused[1].keyword is None


# ---------------------------------------------------------------------------- verification


FACTS = [Fact("F1", "SQL is named in 67.0% of Data Engineer postings (113,118 postings).", 0.67, "share", {}),
         Fact("F2", "Python appears in 81.4% of postings that name Apache Spark (lift 1.42).", 0.814, "share", {})]


def test_verification_accepts_numbers_from_facts():
    v = verify("SQL leads at 67.0% [F1], Python 81.4% with lift 1.42 [F2]; 113,118 postings [F1].",
               FACTS, ["P1"], "question?", {"P1": "text"})
    assert v.ok and v.cited == ["F1", "F2"]


def test_verification_rejects_invented_numbers_and_citations():
    v = verify("SQL is in 72.5% of postings [F1] and growing 30% a year [F9].", FACTS, [], "q", {})
    assert not v.ok
    assert set(v.unverified_numbers) == {"72.5%", "30%"}
    assert v.invalid_citations == ["F9"]


def test_verification_tolerates_rounding_but_not_drift():
    assert verify("About 67% use SQL [F1].", FACTS, [], "q", {}).ok  # 67.0 rounded
    assert not verify("About 68% use SQL [F1].", FACTS, [], "q", {}).ok


def test_verification_allows_years_small_counts_and_question_numbers():
    assert verify("In 2023 the top 3 skills [F1] since 2021.", FACTS, [], "How did 2021 compare?", {}).ok


def test_zero_width_characters_are_removed():
    assert clean("[​F2] ok‍") == "[F2] ok"
    assert verify("SQL 67.0% [​F1]", FACTS, [], "q", {}).cited == ["F1"]


# ---------------------------------------------------------------------------- provider (mocked HTTP)


def _provider(handler):
    return OpenAICompatibleProvider("groq", "https://api.example.test/v1", "test-key", "m",
                                    transport=httpx.MockTransport(handler))


def test_openai_compatible_provider_sends_request_and_parses_answer():
    seen = {}

    def handler(req: httpx.Request):
        seen["auth"] = req.headers["authorization"]
        seen["body"] = req.read()
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hello [F1]​"}}]})

    r = _provider(handler).complete("sys", [{"role": "user", "content": "hi"}])
    assert r.text == "Hello [F1]" and r.provider == "groq"
    assert seen["auth"] == "Bearer test-key" and b'"role":"system"' in seen["body"].replace(b" ", b"")


def test_provider_retries_once_after_short_rate_limit(monkeypatch):
    monkeypatch.setattr("backend.rag.llm.time.sleep", lambda s: None)
    calls = []

    def handler(req):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "2"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    assert _provider(handler).complete("s", []).text == "ok" and len(calls) == 2


@pytest.mark.parametrize("status, match", [(429, "rate limited"), (401, "rejected"), (500, "HTTP 500")])
def test_provider_errors_become_llm_unavailable(status, match):
    headers = {"retry-after": "60"} if status == 429 else {}
    with pytest.raises(LLMUnavailable, match=match):
        _provider(lambda req: httpx.Response(status, headers=headers)).complete("s", [])


# ---------------------------------------------------------------------------- parsing and chat (database)


@pytest.fixture
def loaded(db, tmp_path):  # noqa: F811
    from backend.analytics.aggregations import compute_all
    from backend.analytics.queries import source_id
    from backend.api.cache import clear_all
    from backend.ingestion.extraction import extract_pending
    from backend.ingestion.pipeline import ingest_file
    from backend.ingestion.taxonomy_sync import sync_taxonomy
    from backend.rag import query_processor

    rows = [jobs_row(skills="['python', 'sql', 'spark']", company_name=f"A{i}") for i in range(6)]
    rows += [jobs_row(skills="['sql', 'aws']", company_name=f"B{i}") for i in range(4)]
    rows += [jobs_row(title="Data Scientist", skills="['python', 'r']", company_name=f"C{i}") for i in range(5)]
    ingest_file("lukebarousse_data_jobs", write_csv(tmp_path / "j.csv", rows))
    sync_taxonomy()
    extract_pending()
    compute_all()
    clear_all()
    source_id.cache_clear()
    query_processor.role_catalog.cache_clear()
    yield db
    query_processor.role_catalog.cache_clear()


@requires_db
def test_parse_recognises_roles_skills_categories_and_intents(loaded):
    from backend.rag.query_processor import parse

    p = parse("Which programming languages are requested in data engineering jobs?")
    assert p.roles == ["Data Engineer"] and p.categories == ["Programming Languages"] and p.intent == "top_skills"
    assert parse("What skills go together with Apache Spark?").intent == "associated"
    p = parse("Difference between data scientists and data engineers")
    assert p.intent == "compare_roles" and p.roles == ["Data Scientist", "Data Engineer"]
    assert parse("How has Python demand changed?").intent == "skill_trend"
    assert parse("Which technologies have declined?").direction == "declining"


@requires_db
def test_follow_up_inherits_entities(loaded):
    from backend.rag.query_processor import parse

    first = parse("How common is SQL for data engineers?")
    follow = parse("and for data scientists?", [{"role": "user", "entities": first.entities()}])
    assert follow.skills == ["SQL"] and follow.roles == ["Data Scientist"] and follow.inherited == ["skills"]


@requires_db
def test_chat_api_returns_traceable_facts_in_local_mode(loaded):
    from fastapi.testclient import TestClient

    from backend.main import app

    with TestClient(app) as c:
        assert c.get("/api/assistant/status").json()["mode"].startswith("local")
        r = c.post("/api/assistant/chat", json={"message": "Which skills do data engineers need?"}).json()
    assert r["answer_mode"] == "template" and r["query"]["intent"] == "top_skills"
    facts = {f["id"]: f for f in r["analysis"]["facts"]}
    assert facts["F1"]["value"] == 10  # 10 Data Engineer postings
    sql = next(f for f in facts.values() if f["text"].startswith("#1 SQL"))
    assert sql["value"] == pytest.approx(1.0) and sql["query"]["function"].endswith("top_skills")
    assert r["citations"]["unverified_numbers"] == []  # the template answer passes its own check
    assert any("indexes are not built" in w for w in r["warnings"])  # no FAISS index in the test data dir
    assert r["confidence"]["level"] == "medium"  # tiny sample


@requires_db
def test_associated_skills_lift_in_chat(loaded):
    from backend.rag import analysis as an
    from backend.rag.query_processor import parse

    a = an.run(parse("What skills are associated with Apache Spark?"))
    first = a.facts[1]
    # Spark appears only in the 6 python+sql+spark postings, so P(SQL | Spark) = 100%.
    assert first.unit == "share" and "of postings that name Apache Spark" in first.text
    assert a.base_postings == 6


def test_full_width_brackets_and_uncited_answers():
    assert verify("SQL 67.0% 【F1】", FACTS, [], "q", {}).cited == ["F1"]
    v = verify("SQL is the top skill at 67.0%.", FACTS, [], "q", {})
    assert v.uncited and not v.ok


def test_numbers_from_own_limitations_are_allowed():
    v = verify("Read declines of 10-15% with caution [F1].", FACTS, [], "q", {},
               own_texts=["Read declines of 10-15% with caution."])
    assert v.ok


@requires_db
def test_off_topic_question_is_insufficient(loaded):
    from backend.rag.assistant import chat

    r = chat("What is the best pizza topping?")
    assert r["confidence"]["level"] == "insufficient" and r["analysis"]["facts"] == []


@requires_db
def test_parse_names_ambiguous_skills_in_questions_and_flags_unknown_occupations(loaded):
    from backend.rag.query_processor import parse

    p = parse("How common is Excel in data engineer postings?")
    assert p.skills == ["Excel"] and p.roles == ["Data Engineer"]  # a question names the skill directly
    assert parse("I excel at maths, what should I learn?").skills == []  # the verb is not the skill
    for q, phrase in [("What skills does a pastry chef need?", "pastry chef"),
                      ("Which skills do airline pilots need?", "airline pilots")]:
        p = parse(q)
        assert p.role_unresolved and p.unmatched_role == phrase and p.roles == []
    assert not parse("What skills do I need for data engineering?").role_unresolved
    assert parse("What skills do data scientists need?").roles == ["Data Scientist"]
