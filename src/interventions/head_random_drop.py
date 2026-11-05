"""Head random drop: remove K interactions with a head item, uniformly at random.

The control for llard_head_drop.py (LLaRD-based head drop). That method removes
only head-item interactions, which lowers popularity bias whatever the
selection rule is. This removes the same number from the same candidates (the
team's fixed head items in item_stats.csv) at random, so a difference between
the two is due to the LLM's choice and not to cutting the head. A user keeps
at least ``--min_keep`` interactions, as in llard_head_drop.

    python src/interventions/head_random_drop.py \
        --data data/ml1m --out runs/head_random_drop_test --budget_frac 0.05 --seed 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from contract import ITEM, add_standard_args, load_inputs, write_outputs  # noqa: E402
from llard_head_drop import head_items, remove_in_order  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_standard_args(parser)
    parser.add_argument("--min_keep", type=int, default=1, help="interactions every user keeps")
    args = parser.parse_args()

    train, stats, budget = load_inputs(args)
    rng = np.random.default_rng(args.seed)

    frame = train.reset_index(drop=True).copy()
    frame["_row"] = np.arange(len(frame))
    frame = frame.iloc[rng.permutation(len(frame))]
    candidates = frame[frame[ITEM].isin(head_items(stats))]
    removed = remove_in_order(frame, candidates, budget, args.min_keep)

    keep = np.ones(len(train), dtype=bool)
    keep[removed["_row"].to_numpy()] = False
    edited = train.iloc[keep].reset_index(drop=True)

    write_outputs(
        args,
        train=train,
        edited=edited,
        method="head_random_drop",
        direction="remove",
        extra={"min_keep": args.min_keep, "candidates": int(len(candidates))},
    )


if __name__ == "__main__":
    main()
