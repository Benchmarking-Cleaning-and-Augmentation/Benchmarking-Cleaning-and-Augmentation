"""CoSeRec-inspired augmentation (Youngmin Im).

CoSeRec (Liu et al., 2021) augments interaction sequences with *informative*
operators driven by item correlations, rather than the purely random crop / mask
/ reorder of earlier contrastive methods. Its two informative operators are
**Insert** (add a correlated item next to an existing one) and **Substitute**
(replace an existing item with a correlated one). This file implements both.

This study isolates the effect of the data edit alone, so CoSeRec is adapted
into a data-level preprocessing step rather than a training-time contrastive
objective:

* **Insert** adds a correlated interaction            -> pure addition.
* **Substitute** removes an item and adds a correlated one in its place
  -> one removal + one addition.

A run therefore both adds and removes, so its ``direction`` is ``both`` and the
edit budget counts the symmetric difference: a substitution is two edits (the
removed pair and the added pair), an insertion is one. ``--sub_frac`` is the
fraction of the edit budget spent on substitution (0 = Insert only, the v1
behaviour; 1 = Substitute only).

Item correlation
----------------
Similarity is the **item-item cosine over training co-occurrence**: two items are
related when they appear in the same user's training history, normalised by each
item's own frequency so a blockbuster is not everyone's neighbour. Dependency
-light, CPU-only, deterministic, and reads only the training split.

Contract compliance
-------------------
* Reads ``train.csv`` only; popularity for the bias yardstick is never recomputed.
* Never fabricates a pair already observed for a user, nor one held out in
  valid/test (``contract.heldout_pairs``).
* A substitution never removes a user's last remaining interaction, so no user is
  emptied (which would stop a sequential backbone).
* Fabricated interactions are stamped inside the user's own training time span.
* Deterministic given ``--seed``.

Timestamps (``--stamp``)
------------------------
Only a sequential backbone (SASRec) reads the order; BPR and LightGCN ignore it.

* ``adjacent`` (default) follows the original operators' positions. An inserted
  item is stamped one tick before the item it is correlated with, so it sits
  immediately in front of it in the sequence, as in the reference code
  (``Insert`` puts the similar item before the current one). A substituted item
  takes the removed item's timestamp, so it occupies that item's position.
* ``random`` stamps every new item uniformly inside the user's training span.
  This is how the 2026-11-02 A100 runs were made; pass it to reproduce their
  ``train_edited.csv`` exactly.

``coserec_insert.py`` runs this file with ``sub_frac 0`` under its own method
name: a pure addition, comparable with the ``random_add`` / ``repeat_add``
controls at the same budget.

Usage
-----
    python src/interventions/coserec.py \
        --data data/ml1m --out runs/coserec_K5pct_seed1 \
        --budget_frac 0.05 --seed 1                 # insert + substitute (50/50)

    ... --sub_frac 0      # Insert only
    ... --sub_frac 1      # Substitute only
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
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
    count_edits,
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
    sub_frac: float = 0.5,
    max_tries: int = 50,
    stamp_mode: str = "adjacent",
) -> pd.DataFrame:
    """Return the edited split after Insert + Substitute under the edit budget.

    ``sub_frac`` of the budget is spent on substitution (two edits each) and the
    rest on insertion (one edit each). Users are chosen with probability
    proportional to their history length, as CoSeRec concentrates augmentation on
    the sequences that can carry it; the item inserted or substituted in is a
    similarity-weighted neighbour of an item the user already has.
    """
    if budget <= 0:
        return train.copy()

    items = pd.Index(train[ITEM].unique())
    neighbor_idx, neighbor_weight, item_list = build_neighbors(train, top_n)
    item_arr = np.array(item_list, dtype=object)

    train = train.reset_index(drop=True)
    item_col = train[ITEM].to_numpy()
    time_col = train[TIME].to_numpy()

    rows_by_user: dict[str, list[int]] = defaultdict(list)
    for ridx, user in enumerate(train[USER].to_numpy()):
        rows_by_user[user].append(ridx)

    observed: set[tuple] = set(map(tuple, train[[USER, ITEM]].to_numpy()))
    if heldout:
        observed |= heldout

    users = np.array(list(rows_by_user.keys()), dtype=object)
    lengths = np.array([len(rows_by_user[u]) for u in users], dtype=float)
    user_p = lengths / lengths.sum()
    remaining = {u: len(rows_by_user[u]) for u in users}

    spans = train.groupby(USER)[TIME].agg(["min", "max"])
    med_rating = float(train[RATING].median()) if len(train) else 1.0

    # Two edits per substitution, one per insertion, so they sum to the budget.
    n_sub = int(round(budget * sub_frac)) // 2
    n_ins = budget - 2 * n_sub

    def neighbour_of(item_value) -> object | None:
        pos = items.get_loc(item_value)
        neigh = neighbor_idx[pos]
        if len(neigh) == 0:
            return None
        weight = neighbor_weight[pos]
        pick = neigh[rng.integers(len(neigh))] if weight is None else rng.choice(
            neigh, p=weight
        )
        return item_arr[pick]

    def stamp(user, ridx: int, op: str) -> int:
        lo, hi = int(spans.at[user, "min"]), int(spans.at[user, "max"])
        if stamp_mode == "random":
            return int(rng.integers(lo, hi + 1)) if hi > lo else lo
        anchor = int(time_col[ridx])
        if op == "substitute":
            return anchor
        # One tick earlier puts the new item right in front of its anchor once
        # sorted. At the very start of the span that would leave the span, so the
        # anchor's own stamp is used; the stable sort then places it just after.
        return anchor - 1 if anchor - 1 >= lo else anchor

    remove_rows: set[int] = set()
    added: list[tuple] = []  # (user, item, timestamp)

    # --- Substitute: remove one of the user's items, add a correlated one ---
    done = 0
    for _ in range(max_tries):
        if done >= n_sub:
            break
        cand = rng.choice(users, size=(n_sub - done) * 3 + 1, p=user_p)
        for user in cand:
            if done >= n_sub:
                break
            if remaining[user] <= 1:  # never empty a user
                continue
            rows = rows_by_user[user]
            ridx = rows[rng.integers(len(rows))]
            if ridx in remove_rows:
                continue
            new_item = neighbour_of(item_col[ridx])
            if new_item is None:
                continue
            pair = (user, new_item)
            if pair in observed:
                continue
            observed.add(pair)
            remove_rows.add(ridx)
            remaining[user] -= 1
            added.append((user, new_item, stamp(user, ridx, "substitute")))
            done += 1

    # --- Insert: add a correlated item without removing anything ---
    done = 0
    for _ in range(max_tries):
        if done >= n_ins:
            break
        cand = rng.choice(users, size=(n_ins - done) * 3 + 1, p=user_p)
        for user in cand:
            if done >= n_ins:
                break
            rows = rows_by_user[user]
            ridx = rows[rng.integers(len(rows))]
            new_item = neighbour_of(item_col[ridx])
            if new_item is None:
                continue
            pair = (user, new_item)
            if pair in observed:
                continue
            observed.add(pair)
            added.append((user, new_item, stamp(user, ridx, "insert")))
            done += 1

    keep_mask = np.ones(len(train), dtype=bool)
    if remove_rows:
        keep_mask[list(remove_rows)] = False
    kept = train[keep_mask]

    if not added:
        return kept.reset_index(drop=True)
    extra = pd.DataFrame(added, columns=[USER, ITEM, TIME])
    extra[RATING] = med_rating
    return pd.concat([kept, extra[[USER, ITEM, RATING, TIME]]], ignore_index=True)


def main(method: str = "coserec", default_sub_frac: float = 0.5) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_standard_args(parser)
    parser.add_argument(
        "--top_n", type=int, default=20, help="correlated neighbours per item"
    )
    parser.add_argument(
        "--sub_frac",
        type=float,
        default=default_sub_frac,
        help="fraction of the edit budget spent on substitution "
        "(0 = insert only, 1 = substitute only)",
    )
    parser.add_argument(
        "--stamp",
        choices=("adjacent", "random"),
        default="adjacent",
        help="timestamp for new items: next to the source item (adjacent) or "
        "anywhere in the user's span (random, the 2026-11-02 A100 runs)",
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
        sub_frac=args.sub_frac,
        stamp_mode=args.stamp,
    )

    # Direction follows what actually happened, so the contract check passes
    # whatever the sub_frac: both operators -> "both", insert only -> "add".
    removed, added = count_edits(train, edited)
    if removed and added:
        direction = "both"
    elif added:
        direction = "add"
    elif removed:
        direction = "remove"
    else:
        direction = "none"

    write_outputs(
        args,
        train=train,
        edited=edited,
        method=method,
        direction=direction,
        extra={
            "operator": "insert" if args.sub_frac == 0 else "insert+substitute",
            "similarity": "cooccurrence_cosine",
            "top_n": args.top_n,
            "sub_frac": args.sub_frac,
            "user_weighting": "history_length",
            "stamp": args.stamp,
        },
    )


if __name__ == "__main__":
    main()
