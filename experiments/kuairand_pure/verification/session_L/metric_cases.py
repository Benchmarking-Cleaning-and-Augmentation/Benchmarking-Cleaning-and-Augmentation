"""Session L hand-checked metric cases for KuaiRand-Pure pure-v1.

Each case lists inputs, the value worked out by hand (shown in the comment),
and a definitional reference implementation that counts pairs directly
instead of using ranks, so it shares no code path with a rank-based
evaluator. Running the file asserts every hand value against the reference
and against scikit-learn where it applies. check_evaluator() runs the same
cases through another implementation (session A's evaluator) and reports
any disagreement.

    python experiments/kuairand_pure/verification/session_L/metric_cases.py
"""

from __future__ import annotations

import math
from collections import defaultdict

TOL = 1e-12


# --------------------------------------------------------------------------------------------
# definitional reference implementations
# --------------------------------------------------------------------------------------------
def auc_pairs(scores, labels):
    """P(score_pos > score_neg) + 0.5 * P(tie). None when one class is missing."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    total = 0.0
    for p in pos:
        for n in neg:
            total += 1.0 if p > n else 0.5 if p == n else 0.0
    return total / (len(pos) * len(neg))


def auc_exact(labels, scores):
    """Exact pooled AUC by integer counting over tie groups; no ranks, no floating-point accumulation.

    Twice the number of favourable pairs (a tie counts one half) is an integer, so the
    only rounding is the final division. Works for any score dtype.
    """
    import numpy as np
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores)
    o = np.argsort(s, kind="stable")
    y, s = y[o], s[o]
    _, start, count = np.unique(s, return_index=True, return_counts=True)
    pos = np.add.reduceat(y, start)
    neg = count - pos
    below_neg = np.cumsum(neg) - neg
    twice = 2 * int((pos * below_neg).sum()) + int((pos * neg).sum())
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    return twice / (2 * n_pos * n_neg)


def gauc(users, scores, labels):
    """User AUC weighted by the user's evaluated event count; single-class users excluded."""
    by = defaultdict(lambda: ([], []))
    for u, s, y in zip(users, scores, labels):
        by[u][0].append(s)
        by[u][1].append(y)
    num = den = 0.0
    macro = []
    excluded_users = excluded_events = 0
    for u, (s, y) in by.items():
        a = auc_pairs(s, y)
        if a is None:
            excluded_users += 1
            excluded_events += len(s)
            continue
        num += a * len(s)
        den += len(s)
        macro.append(a)
    return {
        "gauc": num / den if den else None,
        "macro_auc": sum(macro) / len(macro) if macro else None,
        "support_users": len(macro),
        "support_events": int(den),
        "excluded_users": excluded_users,
        "excluded_events": excluded_events,
    }


def exposure_ranking(users, items, scores, labels, k):
    """Per user: unique exposed items, relevance any(click); rank by score desc then item_id asc.

    K is cut at the candidate count. Users without a relevant item are excluded.
    Recall = hits / relevant (standard definition). Returns mean NDCG, mean Recall and support.
    """
    cand = defaultdict(dict)
    for u, i, s, y in zip(users, items, scores, labels):
        rel, sc = cand[u].get(i, (0, s))
        assert sc == s, "one score per (user,item): the model input is the fixed train history"
        cand[u][i] = (max(rel, y), s)
    ndcgs, recalls = [], []
    excluded = 0
    for u, d in cand.items():
        n_rel = sum(r for r, _ in d.values())
        if n_rel == 0:
            excluded += 1
            continue
        ranked = sorted(d.items(), key=lambda kv: (-kv[1][1], kv[0]))
        kk = min(k, len(ranked))
        gains = [r for _, (r, _) in ranked[:kk]]
        dcg = sum(g / math.log2(r + 2) for r, g in enumerate(gains))
        idcg = sum(1 / math.log2(r + 2) for r in range(min(kk, n_rel)))
        ndcgs.append(dcg / idcg)
        recalls.append(sum(gains) / n_rel)
    return {
        "ndcg": sum(ndcgs) / len(ndcgs) if ndcgs else None,
        "recall": sum(recalls) / len(recalls) if recalls else None,
        "support_users": len(ndcgs),
        "excluded_users_without_positive": excluded,
    }


def head_items(freq: dict, frac=0.2):
    """Top frac of the vocabulary by training positive event frequency, ties by item_id ascending."""
    order = sorted(freq, key=lambda i: (-freq[i], i))
    return set(order[: math.floor(frac * len(order))])


def empty_history_scores(vocab):
    """pure-v1 fallback for a user with no training history: score 0 for every item."""
    return {i: 0.0 for i in vocab}


def topk_with_ties(scores: dict, k):
    return [i for i, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


# --------------------------------------------------------------------------------------------
# hand cases
# --------------------------------------------------------------------------------------------
CASES = []

# AUC-1: classic. pos {.35,.8} vs neg {.1,.4}: .35>.1, .35<.4, .8>.1, .8>.4 -> 3/4
CASES.append(("auc_basic", "auc", dict(scores=[0.1, 0.4, 0.35, 0.8], labels=[0, 0, 1, 1]), 0.75))
# AUC-2: tie. pos {.5,.9} vs neg {.5,.2}: .5=.5 (0.5), .5>.2, .9>.5, .9>.2 -> 3.5/4
CASES.append(("auc_tie", "auc", dict(scores=[0.5, 0.5, 0.2, 0.9], labels=[1, 0, 0, 1]), 0.875))
# AUC-3: single class -> undefined
CASES.append(("auc_single_class", "auc", dict(scores=[0.3, 0.7], labels=[1, 1]), None))
# AUC-4: all scores equal (empty-history fallback) -> 0.5
CASES.append(("auc_all_tied", "auc", dict(scores=[0.0] * 4, labels=[1, 0, 1, 0]), 0.5))

# GAUC: u1 = AUC-1 (4 events, .75); u2 pos .2 vs neg .1 (1), .3 (0) -> .5 (3 events);
# u3 only positives -> excluded (2 events). GAUC = (4*.75 + 3*.5)/7 = 4.5/7; macro = (.75+.5)/2
G_USERS = [1, 1, 1, 1, 2, 2, 2, 3, 3]
G_SCORES = [0.1, 0.4, 0.35, 0.8, 0.2, 0.1, 0.3, 0.9, 0.1]
G_LABELS = [0, 0, 1, 1, 1, 0, 0, 1, 1]
CASES.append(("gauc_weighted", "gauc", dict(users=G_USERS, scores=G_SCORES, labels=G_LABELS),
              {"gauc": 4.5 / 7, "macro_auc": 0.625, "support_users": 2, "support_events": 7,
               "excluded_users": 1, "excluded_events": 2}))
# pooled AUC over the same 9 events, 5 pos x 4 neg = 20 pairs:
# .35 -> 3, .8 -> 4, .2 -> 2, .9 -> 4, .1 -> ties with two .1 negatives = 1  => 14/20
CASES.append(("auc_pooled", "auc", dict(scores=G_SCORES, labels=G_LABELS), 0.7))

# Ranking: user 7 exposed to item 3 twice (0 then 1 -> relevant), items 1 (0), 4 (1), 2 (0).
# scores: item3 .9, item1 .9 (tie -> item_id asc puts 1 first), item2 .5, item4 .1
# order 1(0), 3(1), 2(0), 4(1). 4 candidates, 2 relevant.
# K=10 -> K=4: DCG = 1/log2(3) + 1/log2(5); IDCG = 1 + 1/log2(3); recall 2/2
# K=1: top item 1 irrelevant -> NDCG 0, recall 0
# user 8 has no click -> excluded
R = dict(users=[7, 7, 7, 7, 7, 8, 8], items=[3, 3, 1, 4, 2, 5, 6],
         scores=[0.9, 0.9, 0.9, 0.1, 0.5, 0.2, 0.3], labels=[0, 1, 0, 1, 0, 0, 0])
CASES.append(("rank_k10", "rank", dict(R, k=10),
              {"ndcg": (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3)), "recall": 1.0,
               "support_users": 1, "excluded_users_without_positive": 1}))
CASES.append(("rank_k1", "rank", dict(R, k=1),
              {"ndcg": 0.0, "recall": 0.0, "support_users": 1, "excluded_users_without_positive": 1}))
# K=2: order 1(0), 3(1) -> DCG = 1/log2(3); IDCG(min(2,2 rel)) = 1 + 1/log2(3); recall 1/2
CASES.append(("rank_k2", "rank", dict(R, k=2),
              {"ndcg": (1 / math.log2(3)) / (1 + 1 / math.log2(3)), "recall": 0.5,
               "support_users": 1, "excluded_users_without_positive": 1}))

# Popularity head: 10 items, 20% -> 2. freq 9:5, 4:4, 2:4, 7:4 ... -> 9 and the smallest-id 4-count item (2)
FREQ = {1: 1, 2: 4, 3: 0, 4: 4, 5: 2, 6: 1, 7: 4, 8: 0, 9: 5, 10: 3}
CASES.append(("head_ties", "head", dict(freq=FREQ), {9, 2}))

# Empty history: every score 0, top-3 by item_id ascending
CASES.append(("empty_history_topk", "empty", dict(vocab=[5, 2, 9, 1]), [1, 2, 5]))


def run_reference():
    out = []
    for name, kind, inp, expected in CASES:
        if kind == "auc":
            got = auc_pairs(**inp)
        elif kind == "gauc":
            got = gauc(**inp)
        elif kind == "rank":
            got = exposure_ranking(**inp)
        elif kind == "head":
            got = head_items(**inp)
        else:
            got = topk_with_ties(empty_history_scores(**inp), 3)
        assert same(got, expected), (name, got, expected)
        out.append((name, got))
    return out


def same(a, b):
    if isinstance(b, dict) and isinstance(a, dict):
        return a.keys() >= b.keys() and all(same(a[k], b[k]) for k in b)
    if isinstance(b, float) or isinstance(a, float):
        return a is not None and b is not None and abs(a - b) < TOL
    return a == b


def sklearn_crosscheck():
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return "sklearn unavailable"
    for name, kind, inp, expected in CASES:
        if kind == "auc" and expected is not None:
            v = roc_auc_score(inp["labels"], inp["scores"])
            assert abs(v - expected) < TOL, (name, v, expected)
    return "sklearn roc_auc_score agrees on every defined AUC case"


def check_evaluator(auc_fn=None, gauc_fn=None, rank_fn=None, head_fn=None):
    """Run the hand cases through another implementation; returns a list of disagreements."""
    bad = []
    for name, kind, inp, expected in CASES:
        fn = {"auc": auc_fn, "gauc": gauc_fn, "rank": rank_fn, "head": head_fn}.get(kind)
        if fn is None:
            continue
        got = fn(**inp)
        if not same(got, expected):
            bad.append({"case": name, "expected": expected, "got": got})
    return bad


if __name__ == "__main__":
    for name, got in run_reference():
        print(f"ok  {name}: {got}")
    print(sklearn_crosscheck())
