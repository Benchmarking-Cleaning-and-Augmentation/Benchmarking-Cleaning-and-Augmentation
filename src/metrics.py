"""Accuracy and popularity-bias metrics.

This module is deliberately independent of any recommender library. It works on
plain Python/NumPy objects so that it can be unit tested without a GPU and
reused unchanged if the team later swaps RecBole for something else.

Conventions used throughout:

* Item popularity is counted on the *pre-intervention* training data. It is
  passed in as a mapping and never recomputed from an edited training file.
* The item universe is fixed by the caller (all items observed in the original
  dataset). Exposure based metrics include items that were never recommended,
  which is required for Gini and Coverage to be comparable across conditions.
* A user with no test ground truth is skipped by accuracy metrics but still
  contributes to exposure metrics.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Set

import numpy as np


# --------------------------------------------------------------------------- #
# Accuracy
# --------------------------------------------------------------------------- #

def recall_at_k(ranked: Sequence, truth: Set, k: int) -> float:
    """Fraction of a user's ground truth items that appear in the top-k list."""
    if not truth:
        return float("nan")
    hits = sum(1 for item in ranked[:k] if item in truth)
    return hits / len(truth)


def ndcg_at_k(ranked: Sequence, truth: Set, k: int) -> float:
    """Binary relevance NDCG.

    DCG = sum over ranks r of rel_r / log2(r + 1), with rel_r in {0, 1}.
    The ideal DCG places min(k, |truth|) relevant items at the top ranks.
    """
    if not truth:
        return float("nan")
    dcg = 0.0
    for rank, item in enumerate(ranked[:k], start=1):
        if item in truth:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(k, len(truth))
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else float("nan")


def tail_recall_at_k(ranked: Sequence, truth: Set, tail: Set, k: int) -> float:
    """Recall computed only over the tail portion of a user's ground truth.

    Users whose test set contains no tail item are skipped (returns NaN), since
    tail recall is undefined for them. The number of users actually contributing
    is reported separately as ``tail_recall_support``.
    """
    tail_truth = truth & tail
    if not tail_truth:
        return float("nan")
    hits = sum(1 for item in ranked[:k] if item in tail_truth)
    return hits / len(tail_truth)


# --------------------------------------------------------------------------- #
# Popularity bias
# --------------------------------------------------------------------------- #

def arp_at_k(ranked: Sequence, popularity: Dict, k: int) -> float:
    """Average Recommendation Popularity for one user's list.

    Mean pre-intervention interaction count of the recommended items. Reported
    in raw interaction counts, so it is only comparable within a dataset.
    """
    top = ranked[:k]
    if not top:
        return float("nan")
    return float(np.mean([popularity.get(item, 0) for item in top]))


def aplt_at_k(ranked: Sequence, tail: Set, k: int) -> float:
    """Average Percentage of Long Tail items in one user's list."""
    top = ranked[:k]
    if not top:
        return float("nan")
    return sum(1 for item in top if item in tail) / len(top)


def gini(values: Iterable[float]) -> float:
    """Gini coefficient of a non-negative vector.

    0 means every entry is equal, and the maximum (n - 1) / n means a single
    entry holds everything. Zero entries must be included by the caller so that
    items which were never recommended count towards the inequality.
    """
    x = np.sort(np.asarray(list(values), dtype=float))
    n = x.size
    if n == 0:
        return float("nan")
    total = x.sum()
    if total <= 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * x)) / (n * total) - (n + 1.0) / n)


def exposure_gini_at_k(
    all_ranked: Iterable[Sequence], universe: Sequence, k: int
) -> float:
    """Gini over how many times each item in the universe was recommended."""
    position = {item: i for i, item in enumerate(universe)}
    counts = np.zeros(len(universe), dtype=float)
    for ranked in all_ranked:
        for item in ranked[:k]:
            idx = position.get(item)
            if idx is not None:
                counts[idx] += 1.0
    return gini(counts)


def catalog_coverage_at_k(
    all_ranked: Iterable[Sequence], universe: Sequence, k: int
) -> float:
    """Share of the catalogue that appears in at least one recommendation list."""
    universe_set = set(universe)
    seen: Set = set()
    for ranked in all_ranked:
        for item in ranked[:k]:
            if item in universe_set:
                seen.add(item)
    return len(seen) / len(universe_set) if universe_set else float("nan")


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #

def evaluate_run(
    topk: Dict[object, List],
    truth: Dict[object, Set],
    popularity: Dict,
    universe: Sequence,
    tail: Set,
    ks: Sequence[int] = (10, 20, 50),
) -> Dict[str, float]:
    """Compute every metric for one run.

    Parameters
    ----------
    topk
        Mapping from user id to that user's ranked item list, longest k first.
    truth
        Mapping from user id to the set of held out test items.
    popularity
        Pre-intervention interaction count per item.
    universe
        The fixed item catalogue.
    tail
        Items belonging to the tail partition.
    ks
        Cut-offs to report.

    Returns
    -------
    A flat dictionary of metric name to value, suitable for one row of a results
    table. Accuracy metrics are averaged over users that have ground truth;
    exposure metrics are computed over every user that received a list.
    """
    users = sorted(topk.keys(), key=str)
    out: Dict[str, float] = {
        "n_users_ranked": float(len(users)),
        "n_users_with_truth": float(sum(1 for u in users if truth.get(u))),
    }

    for k in ks:
        recalls, ndcgs, arps, aplts, tail_recalls = [], [], [], [], []
        for user in users:
            ranked = topk[user]
            user_truth = truth.get(user, set())

            arps.append(arp_at_k(ranked, popularity, k))
            aplts.append(aplt_at_k(ranked, tail, k))

            if user_truth:
                recalls.append(recall_at_k(ranked, user_truth, k))
                ndcgs.append(ndcg_at_k(ranked, user_truth, k))
                tr = tail_recall_at_k(ranked, user_truth, tail, k)
                if not math.isnan(tr):
                    tail_recalls.append(tr)

        lists = [topk[u] for u in users]
        out[f"recall@{k}"] = _mean(recalls)
        out[f"ndcg@{k}"] = _mean(ndcgs)
        out[f"arp@{k}"] = _mean(arps)
        out[f"aplt@{k}"] = _mean(aplts)
        out[f"tail_recall@{k}"] = _mean(tail_recalls)
        out[f"tail_recall_support@{k}"] = float(len(tail_recalls))
        out[f"gini@{k}"] = exposure_gini_at_k(lists, universe, k)
        out[f"coverage@{k}"] = catalog_coverage_at_k(lists, universe, k)

    return out


def _mean(values: Sequence[float]) -> float:
    clean = [v for v in values if not math.isnan(v)]
    return float(np.mean(clean)) if clean else float("nan")
