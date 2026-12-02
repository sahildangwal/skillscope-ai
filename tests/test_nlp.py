"""Unit tests for preprocessing, taxonomy, baseline and hybrid skill extraction."""

from pathlib import Path

import pytest

from backend.evaluation.nlp_evaluation import score
from backend.nlp import baseline
from backend.nlp.skill_extractor import HybridSkillExtractor
from backend.nlp.skill_taxonomy import Taxonomy, TaxonomyError, get_taxonomy, load_taxonomy
from backend.preprocessing.cleaner import TextCleaner, content_hash, normalize_text


@pytest.fixture(scope="module")
def extractor():
    return HybridSkillExtractor()


# ---------------------------------------------------------------------------- cleaning


def test_normalize_text_strips_html_entities_and_whitespace():
    assert normalize_text("<p>Python&nbsp;&amp;   SQL</p>\n") == "Python & SQL"
    assert normalize_text(None) == ""


def test_content_hash_ignores_formatting_differences():
    assert content_hash("Build  pipelines", "SQL") == content_hash("<b>Build pipelines</b>", "SQL")
    assert content_hash("a", "b") != content_hash("ab", "")


def test_cleaner_lemmatises_and_keeps_technology_symbols():
    out = TextCleaner().clean("Building data pipelines with C++ and C# on the servers")
    assert "pipeline" in out.split() and "server" in out.split()
    assert "data" in out.split() and "datum" not in out.split()
    assert "c++" in out.split() and "c#" in out.split()
    assert "the" not in out.split()


# ---------------------------------------------------------------------------- taxonomy


def test_taxonomy_loads_and_is_consistent():
    tax = load_taxonomy()
    assert len(tax) > 300
    assert all(e.category_key in tax.categories for e in tax.skills.values())


def test_token_normalisation_of_real_dataset_forms():
    tax = get_taxonomy()
    assert tax.normalize_token("golang") == "Go"
    assert tax.normalize_token("r") == "R"
    assert tax.normalize_token("word") == "Microsoft Word"  # token-only alias
    assert tax.normalize_token("Amazon Web Services") == "AWS"
    assert tax.normalize_token("flow") is None  # deliberately unmapped


def _mini(skills):
    return {"version": 1, "categories": {"x": "X"}, "skills": skills}


def test_taxonomy_rejects_alias_claimed_by_two_skills():
    with pytest.raises(TaxonomyError, match="claimed"):
        Taxonomy(_mini([{"name": "A", "cat": "x", "aliases": ["dup"]},
                        {"name": "B", "cat": "x", "aliases": ["dup"]}]))


def test_taxonomy_rejects_compound_alias_hiding_a_skill():
    with pytest.raises(TaxonomyError, match="joins two different skills"):
        Taxonomy(_mini([{"name": "Debugging", "cat": "x"},
                        {"name": "Troubleshooting", "cat": "x",
                         "aliases": ["debugging and troubleshooting"]}]))


def test_taxonomy_rejects_unknown_category():
    with pytest.raises(TaxonomyError, match="unknown category"):
        Taxonomy(_mini([{"name": "A", "cat": "nope"}]))


# ---------------------------------------------------------------------------- extraction


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Programming languages (e.g., Java, Python, R) and C++ or C#",
         {"Java", "Python", "R", "C++", "C#"}),
        ("Experience with Spark, Kafka and Airflow; build data pipelines in Go.",
         {"Apache Spark", "Apache Kafka", "Apache Airflow", "Data Pipelines", "Go"}),
        ("ASP.NET and .NET Core; Node.js", {"ASP.NET", ".NET", "Node.js"}),
        ("CI/CD; UI/UX design; RESTful APIs", {"CI/CD", "UI Design", "UX Design", "REST APIs"}),
        ("Monitoring and troubleshooting skills", {"Monitoring", "Troubleshooting"}),
        ("Provide IT support", {"IT Support"}),
    ],
)
def test_extracts_expected_skills(extractor, text, expected):
    assert extractor.skills(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Developers who excel at teamwork; go to market strategy; R&D budget",
        "We spark innovation and respond with swift decisions.",
        "Visit the island of Java for coffee.",
        "ensuring it supports business processes",
    ],
)
def test_ambiguous_words_in_plain_english_are_rejected(extractor, text):
    assert extractor.skills(text) == set()


def test_matches_carry_method_span_and_evidence(extractor):
    text = "Strong Java and SQL skills"
    by_skill = {m.skill: m for m in extractor.extract(text, field="skills")}
    assert by_skill["Java"].method == "context"
    assert by_skill["SQL"].method == "rule"
    m = by_skill["SQL"]
    assert text[m.start:m.end] == m.text == "SQL" and m.field == "skills"


def test_plural_concepts_match(extractor):
    assert "Data Pipelines" in extractor.skills("maintain data pipelines")
    assert "Data Warehousing" in extractor.skills("load into data warehouses")


# ---------------------------------------------------------------------------- baseline & metrics


def test_baseline_comma_split_matches_original_behaviour():
    raw = "Network management Troubleshooting Network security IT certifications (e.g., CCNA)"
    assert baseline.comma_split(raw) == [
        "Network management Troubleshooting Network security IT certifications (e.g.", "CCNA)"]


def test_baseline_canonical_mapping_counts_unmapped_strings():
    mapped, unmapped = baseline.to_canonical(["Python", "Adobe Photoshop", "CCNA)"])
    assert mapped == {"Python", "Adobe Photoshop"}
    assert unmapped == ["CCNA)"]


def test_score_micro_averages():
    m = score([{"a", "b"}, {"c"}], [{"a"}, {"c", "d"}])
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 1)
    assert m["precision"] == m["recall"] == pytest.approx(2 / 3, abs=1e-4)


# ---------------------------------------------------------------------------- semantic (needs model)


def _model_cached() -> bool:
    cache = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2"
    return cache.exists()


@pytest.mark.skipif(not _model_cached(), reason="sentence-transformer model not downloaded")
def test_semantic_term_mapping():
    from backend.nlp.semantic_matcher import SemanticSkillMatcher

    k8s, gardening = SemanticSkillMatcher().match_terms(
        ["kubernetes container orchestration", "enjoys gardening at weekends"], threshold=0.6
    )
    assert k8s and k8s[0][0] == "Kubernetes"
    assert gardening == []  # nothing in the taxonomy is close enough
