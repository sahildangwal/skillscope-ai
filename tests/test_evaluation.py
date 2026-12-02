"""Evaluation centre (Phase 13): result matching, ranking metrics and the generator safeguards they measure."""

import datetime as dt
import decimal

import pytest

from backend.evaluation.nl2sql_eval import results_match, values_equal
from backend.evaluation.retrieval_eval import is_relevant, metrics, paired_bootstrap


# ----------------------------------------------------------------------------- NL2SQL execution accuracy


def test_values_match_across_types_rounding_and_percent_scale():
    assert values_equal("Python", "python ")
    assert values_equal(dt.date(2023, 1, 1), "2023-01-01")
    assert values_equal(decimal.Decimal("64.0"), 64)
    assert values_equal(13.6, 13.64)  # rounding to a different number of decimals
    assert values_equal(64.0, 0.64)  # a share as a percentage or as a fraction
    assert not values_equal(64.0, 0.70)
    assert not values_equal(12331, 12330)  # counts must be exact (0.06 tolerance is for rounded shares)


def test_results_match_ignores_names_order_of_columns_and_extra_columns():
    gold = [["Python", 10], ["SQL", 8]]
    assert results_match(gold, [[10, "Python", 55.5], [8, "SQL", 44.4]], ordered=True)[0]
    assert results_match(gold, [["SQL", 8], ["Python", 10]], ordered=False)[0]
    assert not results_match(gold, [["SQL", 8], ["Python", 10]], ordered=True)[0]  # rankings keep their order
    ok, why = results_match(gold, [["Python", 10]], ordered=False)
    assert not ok and "row count" in why
    # Columns must line up within rows, not just as separate multisets.
    assert not results_match([["a", 1], ["b", 2]], [["a", 2], ["b", 1]], ordered=False)[0]
    assert results_match([], [], ordered=False)[0]


def test_rule_generator_limits_and_declines():
    from backend.nl2sql.engine import DECLINE, _limit

    assert _limit("What are the top 10 skills?") == 10
    assert _limit("Which 5 countries have the most postings?") == 5
    assert _limit("the 20 most requested skills") == 20
    assert _limit("Python share in 2023") == 15  # a year is not a limit
    for q in ("Delete all postings", "drop the skills table", "What is the average pay?",
              "Which candidates applied?", "Will Python grow?", "show the server version"):
        assert DECLINE.search(q), q
    assert not DECLINE.search("What are the top skills for data engineers?")


# ----------------------------------------------------------------------------- retrieval metrics


def test_ranking_metrics_on_hand_checked_lists():
    m = metrics([False, True, False, False, True, False, False, False, False, False], n_relevant=4)
    assert m["p@5"] == pytest.approx(0.4) and m["p@10"] == pytest.approx(0.2)
    assert m["mrr"] == pytest.approx(0.5)
    assert m["recall@10"] == pytest.approx(0.5)
    ideal = metrics([True, True, True, True] + [False] * 6, n_relevant=4)
    assert ideal["ndcg@10"] == pytest.approx(1.0)
    assert metrics([False] * 10, n_relevant=None) == {"p@5": 0, "p@10": 0, "mrr": 0, "ndcg@10": 0, "recall@10": None}


def test_relevance_rules():
    meta = {"roles": {"Data Engineer": 3, "Software Engineer": 1}, "skills": ["Python", "Apache Spark", "SQL"]}
    assert is_relevant(meta, {"role": "Software Engineer", "skills": ["Python"]}, "real")
    assert not is_relevant(meta, {"role": "Data Scientist", "skills": ["Python"]}, "real")
    assert not is_relevant(meta, {"skills": ["Python", "AWS"]}, "real")
    assert is_relevant({"roles": {"Data Engineer": 9}}, {"roles": ["ETL Developer", "Data Engineer"]}, "synthetic")


def test_paired_bootstrap():
    same = paired_bootstrap([0.5, 0.7, 0.9], [0.5, 0.7, 0.9])
    assert same["mean_diff"] == 0 and same["ci95"] == [0, 0]
    better = paired_bootstrap([1.0] * 20, [0.5] * 20)
    assert better["mean_diff"] == pytest.approx(0.5) and better["ci95"][0] > 0
