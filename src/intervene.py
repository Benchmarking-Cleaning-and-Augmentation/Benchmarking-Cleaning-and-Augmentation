"""Apply a data-level intervention to the training split under a fixed budget.

Only the training split is ever touched. The validation and test splits stay
exactly as prepare_data.py wrote them, so every condition is scored against the
same ground truth.

Four interventions are implemented here. They are the baseline and the two
control arms of the study design, plus a random addition control; the actual
cleaning and augmentation methods are implemented by the rest of the team and
only have to write the same two output files.

    baseline      Copy the training split unchanged. The reference point for
                  "does editing help at all".
    random_drop   Remove K interactions chosen uniformly at random. The control
                  for cleaning: if a cleaning method does no better than this,
                  the gain came from reducing data volume rather than from the
                  selection rule.
    random_add    Add K unobserved (user, item) pairs chosen uniformly at
                  random. The control for augmentation: it adds volume with no
                  preference signal at all.
    repeat_add    Duplicate K existing training interactions chosen uniformly at
                  random. This adds mass without adding any new pair, so it
                  isolates the effect of reweighting from the effect of
                  introducing new edges.

Output contract
---------------
Every intervention, including those written by other team members, must produce
exactly these two files in its output directory:

    train_edited.csv   columns user_id, item_id, rating, timestamp
    manifest.json      method, budget, n_edits_actual, seed, direction, and the
                       path of the data directory it was derived from

run_backbone.py and evaluate.py read nothing else, which is what keeps the
pipelines independent of one another.

Usage
-----
    python src/intervene.py --data data/ml1m --method baseline \
        --out runs/baseline_seed1 --seed 1

    python src/intervene.py --data data/ml1m --method random_drop \
        --budget_frac 0.05 --out runs/randomdrop_K5pct_seed1 --seed 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "interventions"))

from contract import (  # noqa: E402
    ITEM,
    RATING,
    TIME,
    USER,
    add_standard_args,
    load_inputs,
    write_outputs,
)

METHODS = ("baseline", "random_drop", "random_add", "repeat_add")


def random_drop(train: pd.DataFrame, k: int, rng: np.random.Generator) -> pd.DataFrame:
    """Remove k interactions uniformly at random."""
    if k > len(train):
        raise SystemExit(
            f"the budget of {k} edits is larger than the {len(train)} training "
            f"interactions. A budget is meant to be a small fraction of the "
            f"data; check --budget_frac."
        )
    drop_positions = rng.choice(len(train), size=k, replace=False)
    mask = np.ones(len(train), dtype=bool)
    mask[drop_positions] = False
    return train.iloc[mask].reset_index(drop=True)


def repeat_add(train: pd.DataFrame, k: int, rng: np.random.Generator) -> pd.DataFrame:
    """Duplicate k existing interactions, sampled uniformly with replacement."""
    if k <= 0:
        return train.copy()
    positions = rng.choice(len(train), size=k, replace=True)
    extra = train.iloc[positions].copy()
    return pd.concat([train, extra], ignore_index=True)


def random_add(
    train: pd.DataFrame,
    k: int,
    universe: np.ndarray,
    rng: np.random.Generator,
    max_tries: int = 20,
) -> pd.DataFrame:
    """Add k unobserved (user, item) pairs sampled uniformly.

    Sampling is rejective: candidates that already exist in train are discarded
    and resampled. The loop gives up after max_tries rounds, which only matters
    for very dense data; the number actually added is recorded in the manifest.
    """
    if k <= 0:
        return train.copy()

    users = train[USER].unique()
    observed = set(map(tuple, train[[USER, ITEM]].to_numpy()))

    # Every fabricated interaction is stamped just after the last real training
    # one. The timestamp is inert for BPR and LightGCN, which ignore order, and
    # the splits are already fixed by this point so it cannot move anything
    # between train and test. It would matter to a sequential model, which would
    # see all of them appended to the end of each user's history.
    synthetic_time = int(train[TIME].max()) + 1 if len(train) else 0

    collected: list[tuple] = []
    for _ in range(max_tries):
        need = k - len(collected)
        if need <= 0:
            break
        cand_users = rng.choice(users, size=need * 2)
        cand_items = rng.choice(universe, size=need * 2)
        for user, item in zip(cand_users, cand_items):
            pair = (user, item)
            if pair in observed:
                continue
            observed.add(pair)
            collected.append(pair)
            if len(collected) >= k:
                break

    if not collected:
        return train.copy()

    extra = pd.DataFrame(collected, columns=[USER, ITEM])
    extra[RATING] = float(train[RATING].median()) if len(train) else 1.0
    extra[TIME] = synthetic_time
    return pd.concat([train, extra[[USER, ITEM, RATING, TIME]]], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # The shared arguments come from contract.py, the same helper the team's own
    # methods use, so the controls and the methods cannot drift apart in how
    # they read a budget or write a manifest.
    add_standard_args(parser)
    parser.add_argument("--method", required=True, choices=METHODS)
    args = parser.parse_args()

    train, stats, k = load_inputs(args)
    universe = stats[ITEM].to_numpy()
    rng = np.random.default_rng(args.seed)

    if args.method == "baseline":
        edited = train.copy()
        direction = "none"
    elif args.method == "random_drop":
        edited = random_drop(train, k, rng)
        direction = "remove"
    elif args.method == "repeat_add":
        edited = repeat_add(train, k, rng)
        direction = "add"
    elif args.method == "random_add":
        edited = random_add(train, k, universe, rng)
        direction = "add"
    else:  # pragma: no cover - argparse restricts the choices
        raise SystemExit(f"unknown method {args.method}")

    write_outputs(args, train=train, edited=edited, method=args.method, direction=direction)


if __name__ == "__main__":
    main()
