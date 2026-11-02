"""CoSeRec-inspired augmentation (Youngmin Im).

CoSeRec (Liu et al., 2021) augments interaction sequences with *informative*
operators driven by item correlations, rather than the purely random crop / mask
/ reorder of earlier contrastive methods. Its two informative operators are
Substitute (replace an item with a correlated one) and Insert (add a correlated
item next to an existing one).

This study isolates the effect of the data edit alone, so CoSeRec is adapted
into a data-level preprocessing step rather than a training-time contrastive
objective. This file implements the **Insert** operator, which is the one that
purely *adds* interactions and therefore maps cleanly onto ``direction="add"``
under the shared edit budget. (Substitute removes and adds at once; it would be
a ``direction="both"`` variant and is left for later.)

Item correlation
----------------
CoSeRec picks the inserted item from an item-similarity model. Here similarity is
the **item-item cosine over training co-occurrence**: two items are related when
they appear in the same user's training history, and the cosine normalises that
by each item's own frequency so a blockbuster is not everyone's neighbour. This
keeps the method dependency-light, CPU-only and deterministic, and it reads only
the training split, so it never sees validation or test.

Contract compliance
-------------------
* Reads ``train.csv`` only. Popularity for the *bias yardstick* is never
  recomputed (co-occurrence here is the method's own internal signal, not the
  evaluation yardstick in ``item_stats.csv``).
* Never inserts a pair already observed for a user, nor any pair held out in
  valid/test (``contract.heldout_pairs``); ``write_outputs`` also rejects a leak
  centrally.
* Fabricated interactions are stamped inside the user's own training time span,
  so they stay in the training period and do not pile up at the sequence end
  where a sequential backbone would weight them most.
* Deterministic given ``--seed``.

Usage
-----
    python src/interventions/coserec.py \
        --data data/ml1m --out runs/coserec_K5pct_seed1 \
        --budget_frac 0.05 --seed 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

from contract import (  # noqa: E402
    ITEM,
    RATING,
    TIME,
    USER,
    add_standard_args,
    heldout_pairs,
    load_inputs,
    write_outputs,
)


def build_neighbors(
    train: pd.DataFrame, top_n: int
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    """Top-``top_n`` correlated items for each item, by co-occurrence cosine.

    Returns ``(neighbor_idx, neighbor_weight, items)`` where the two lists are
    indexed by an item's integer position in ``items``. ``neighbor_weight`` is
    the similarity, renormalised to sum to one so it can drive a weighted draw.
    """
    users = pd.Index(train[USER].unique())
    items = pd.Index(train[ITEM].unique())
    u = users.get_indexer(train[USER])
    i = items.get_indexer(train[ITEM])

    # Binary user-item matrix; duplicate (user, item) rows collapse to one so a
    # repeated interaction does not inflate co-occurrence.
    mat = sparse.csr_matrix(
        (np.ones(len(train)), (u, i)), shape=(len(users), len(items))
    )
    mat.data[:] = 1.0
    mat.sum_duplicates()
    mat.data[:] = 1.0

    cooc = (mat.T @ mat).tocsr()  # item x item co-occurrence counts
    freq = cooc.diagonal().copy()  # users who have each item
    inv_norm = np.zeros_like(freq)
    nonzero = freq > 0
    inv_norm[nonzero] = 1.0 / np.sqrt(freq[nonzero])

    neighbor_idx: list[np.ndarray] = []
    neighbor_weight: list[np.ndarray] = []
    for item_pos in range(len(items)):
        row = cooc.getrow(item_pos)
        cols = row.indices
        vals = row.data * inv_norm[item_pos] * inv_norm[cols]
        keep = cols != item_pos  # drop self-correlation
        cols, vals = cols[keep], vals[keep]
        if len(cols) == 0:
            neighbor_idx.append(np.empty(0, dtype=np.int64))
            neighbor_weight.append(np.empty(0, dtype=np.float64))
            continue
        if len(cols) > top_n:
            top = np.argpartition(vals, -top_n)[-top_n:]
            cols, vals = cols[top], vals[top]
        total = vals.sum()
        neighbor_idx.append(cols.astype(np.int64))
        neighbor_weight.append(vals / total if total > 0 else None)

    return neighbor_idx, neighbor_weight, items.tolist()


def apply(
    train: pd.DataFrame,
    stats: pd.DataFrame,
    budget: int,
    rng: np.random.Generator,
    heldout: set | None = None,
    top_n: int = 20,
    max_tries: int = 50,
) -> pd.DataFrame:
    """Insert ``budget`` correlated interactions and return the edited split.

    Users are chosen with probability proportional to their history length, which
    is how CoSeRec concentrates augmentation on the sequences that can carry it.
    For each insertion an anchor item is drawn from the user's history and a
    correlated neighbour of that anchor is sampled by similarity. A candidate is
    rejected if the user already has that item, if it is held out, or if this run
    already inserted it, and resampled.
    """
    if budget <= 0:
        return train.copy()

    items = pd.Index(train[ITEM].unique())
    neighbor_idx, neighbor_weight, item_list = build_neighbors(train, top_n)
    item_arr = np.array(item_list, dtype=object)

    # Per-user history as item positions, and the set of observed pairs to avoid.
    user_pos: dict[str, np.ndarray] = {}
    observed: set[tuple[str, str]] = set(map(tuple, train[[USER, ITEM]].to_numpy()))
    if heldout:
        observed |= heldout
    for user, group in train.groupby(USER, sort=False):
        user_pos[user] = items.get_indexer(group[ITEM])

    users = np.array(list(user_pos.keys()), dtype=object)
    lengths = np.array([len(user_pos[u]) for u in users], dtype=float)
    user_p = lengths / lengths.sum()

    # Timestamps stay inside each user's own training span, as random_add does.
    spans = train.groupby(USER)[TIME].agg(["min", "max"])

    collected: list[tuple[str, str, int]] = []  # (user, item, timestamp)
    for _ in range(max_tries):
        need = budget - len(collected)
        if need <= 0:
            break
        cand_users = rng.choice(users, size=need * 2, p=user_p)
        for user in cand_users:
            if len(collected) >= budget:
                break
            hist = user_pos[user]
            anchor = hist[rng.integers(len(hist))]
            neigh = neighbor_idx[anchor]
            if len(neigh) == 0:
                continue
            weight = neighbor_weight[anchor]
            choice = neigh[rng.integers(len(neigh))] if weight is None else rng.choice(
                neigh, p=weight
            )
            item = item_arr[choice]
            pair = (user, item)
            if pair in observed:
                continue
            observed.add(pair)
            lo, hi = int(spans.at[user, "min"]), int(spans.at[user, "max"])
            ts = int(rng.integers(lo, hi + 1)) if hi > lo else lo
            collected.append((user, item, ts))

    if not collected:
        return train.copy()

    extra = pd.DataFrame(collected, columns=[USER, ITEM, TIME])
    extra[RATING] = float(train[RATING].median()) if len(train) else 1.0
    return pd.concat(
        [train, extra[[USER, ITEM, RATING, TIME]]], ignore_index=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_standard_args(parser)
    parser.add_argument(
        "--top_n", type=int, default=20, help="correlated neighbours per item"
    )
    args = parser.parse_args()

    train, stats, budget = load_inputs(args)
    rng = np.random.default_rng(args.seed)

    edited = apply(
        train,
        stats,
        budget,
        rng,
        heldout=heldout_pairs(args.data),
        top_n=args.top_n,
    )

    write_outputs(
        args,
        train=train,
        edited=edited,
        method="coserec",
        direction="add",
        extra={
            "operator": "insert",
            "similarity": "cooccurrence_cosine",
            "top_n": args.top_n,
            "user_weighting": "history_length",
        },
    )


if __name__ == "__main__":
    main()
