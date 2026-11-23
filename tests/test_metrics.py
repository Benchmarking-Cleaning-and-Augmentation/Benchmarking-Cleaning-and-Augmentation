"""Unit tests for the metric implementations.

Every expected value here is computed by hand in the comments so that a future
change to metrics.py cannot silently alter the numbers the paper reports.

Run with:  python -m pytest tests -q      (from the repository root)
"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metrics import (  # noqa: E402
    aplt_at_k,
    arp_at_k,
    catalog_coverage_at_k,
    evaluate_run,
    exposure_gini_at_k,
    gini,
    ndcg_at_k,
    recall_at_k,
    tail_recall_at_k,
)


# --------------------------------------------------------------------------- #
# Accuracy
# --------------------------------------------------------------------------- #

def test_recall_counts_only_within_cutoff():
    # truth = {a, b}; top-2 contains a only  ->  1 / 2
    assert recall_at_k(["a", "x", "b"], {"a", "b"}, k=2) == pytest.approx(0.5)
    # at k = 3 both are found  ->  2 / 2
    assert recall_at_k(["a", "x", "b"], {"a", "b"}, k=3) == pytest.approx(1.0)


def test_recall_is_nan_without_ground_truth():
    assert math.isnan(recall_at_k(["a"], set(), k=10))


def test_ndcg_single_relevant_item_at_rank_two():
    # DCG  = 1 / log2(3)      = 0.6309297535714574
    # IDCG = 1 / log2(2)      = 1.0
    assert ndcg_at_k(["x", "a", "y"], {"a"}, k=3) == pytest.approx(0.6309297535714574)


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k(["a", "b", "x"], {"a", "b"}, k=3) == pytest.approx(1.0)


def test_ndcg_idcg_is_capped_by_cutoff():
    # truth has 3 items but k = 2, so IDCG = 1/log2(2) + 1/log2(3) = 1.6309297
    # the list finds b at rank 1 and c at rank 2, so DCG equals IDCG
    assert ndcg_at_k(["b", "c"], {"a", "b", "c"}, k=2) == pytest.approx(1.0)


def test_tail_recall_ignores_head_ground_truth():
    # truth = {h, t1, t2}, tail = {t1, t2}; top-3 contains h and t1
    # tail truth = {t1, t2}, hits = 1  ->  0.5
    value = tail_recall_at_k(["h", "t1", "z"], {"h", "t1", "t2"}, {"t1", "t2"}, k=3)
    assert value == pytest.approx(0.5)


def test_tail_recall_is_nan_when_user_has_no_tail_truth():
    assert math.isnan(tail_recall_at_k(["t1"], {"h"}, {"t1", "t2"}, k=3))


# --------------------------------------------------------------------------- #
# Popularity bias
# --------------------------------------------------------------------------- #

def test_arp_averages_pre_intervention_counts():
    popularity = {"a": 100, "b": 50, "c": 0}
    # mean of 100, 50, 0 = 50
    assert arp_at_k(["a", "b", "c"], popularity, k=3) == pytest.approx(50.0)


def test_arp_treats_unknown_items_as_zero_popularity():
    assert arp_at_k(["a", "unseen"], {"a": 10}, k=2) == pytest.approx(5.0)


def test_aplt_is_the_tail_share_of_the_list():
    assert aplt_at_k(["h", "t1", "t2", "h2"], {"t1", "t2"}, k=4) == pytest.approx(0.5)


def test_gini_is_zero_for_a_uniform_vector():
    assert gini([1, 1, 1, 1]) == pytest.approx(0.0)


def test_gini_reaches_its_maximum_for_full_concentration():
    # for n entries the maximum attainable Gini is (n - 1) / n = 0.75
    assert gini([0, 0, 0, 1]) == pytest.approx(0.75)


def test_gini_of_an_all_zero_vector_is_zero():
    assert gini([0, 0, 0]) == pytest.approx(0.0)


def test_exposure_gini_counts_never_recommended_items():
    universe = ["a", "b", "c", "d"]
    # both users receive [a, b], so exposure = a:2, b:2, c:0, d:0
    # sorted ascending [0, 0, 2, 2], n = 4, total = 4
    # sum(i * x) = 1*0 + 2*0 + 3*2 + 4*2 = 14
    # G = 2*14 / (4*4) - 5/4 = 1.75 - 1.25 = 0.5
    lists = [["a", "b"], ["a", "b"]]
    assert exposure_gini_at_k(lists, universe, k=2) == pytest.approx(0.5)


def test_coverage_is_the_share_of_the_fixed_universe():
    universe = ["a", "b", "c", "d", "e"]
    lists = [["a", "b"], ["b", "c"]]
    # distinct recommended = {a, b, c} -> 3 / 5
    assert catalog_coverage_at_k(lists, universe, k=2) == pytest.approx(0.6)


def test_coverage_ignores_items_outside_the_universe():
    universe = ["a", "b"]
    lists = [["a", "ghost"]]
    assert catalog_coverage_at_k(lists, universe, k=2) == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #

def test_evaluate_run_assembles_a_full_row():
    universe = ["h1", "h2", "t1", "t2", "t3"]
    popularity = {"h1": 100, "h2": 80, "t1": 2, "t2": 1, "t3": 1}
    tail = {"t1", "t2", "t3"}
    topk = {
        "u1": ["h1", "t1"],
        "u2": ["h1", "h2"],
    }
    truth = {
        "u1": {"t1"},
        "u2": {"h2"},
    }

    row = evaluate_run(topk, truth, popularity, universe, tail, ks=(2,))

    # u1: recall = 1/1 = 1, ndcg = (1/log2(3)) / 1 = 0.63093
    # u2: recall = 1/1 = 1, ndcg = (1/log2(3)) / 1 = 0.63093
    assert row["recall@2"] == pytest.approx(1.0)
    assert row["ndcg@2"] == pytest.approx(0.6309297535714574)

    # arp: u1 = (100 + 2)/2 = 51, u2 = (100 + 80)/2 = 90  ->  mean 70.5
    assert row["arp@2"] == pytest.approx(70.5)

    # aplt: u1 = 1/2, u2 = 0/2  ->  mean 0.25
    assert row["aplt@2"] == pytest.approx(0.25)

    # only u1 has tail ground truth, and it is hit  ->  1.0 over 1 user
    assert row["tail_recall@2"] == pytest.approx(1.0)
    assert row["tail_recall_support@2"] == pytest.approx(1.0)

    # distinct recommended = {h1, h2, t1} -> 3 / 5
    assert row["coverage@2"] == pytest.approx(0.6)

    # exposure h1:2, h2:1, t1:1, t2:0, t3:0 -> sorted [0,0,1,1,2], n=5, total=4
    # sum(i*x) = 1*0+2*0+3*1+4*1+5*2 = 17
    # G = 2*17/(5*4) - 6/5 = 1.7 - 1.2 = 0.5
    assert row["gini@2"] == pytest.approx(0.5)

    assert row["n_users_ranked"] == pytest.approx(2.0)
    assert row["n_users_with_truth"] == pytest.approx(2.0)


def test_evaluate_run_skips_users_without_truth_for_accuracy_only():
    universe = ["a", "b", "c"]
    popularity = {"a": 5, "b": 3, "c": 1}
    topk = {"u1": ["a"], "u2": ["b"]}
    truth = {"u1": {"a"}}  # u2 has no ground truth

    row = evaluate_run(topk, truth, popularity, universe, tail={"c"}, ks=(1,))

    # accuracy averaged over u1 only
    assert row["recall@1"] == pytest.approx(1.0)
    assert row["n_users_with_truth"] == pytest.approx(1.0)
    # exposure still sees both lists: coverage = {a, b} / 3
    assert row["coverage@1"] == pytest.approx(2 / 3)
    assert row["n_users_ranked"] == pytest.approx(2.0)
