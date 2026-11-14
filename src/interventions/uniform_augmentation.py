"""Uniform augmentation: add distinct unseen user/item pairs at random.

The addition counterpart of uniform_prune. Users and catalogue items are
sampled independently and uniformly; training, validation and test pairs are
excluded. This is the existing random_add control under a standalone method
name, not a new preference-aware augmentation algorithm.

    python run_grid.py --data data/amazon_baby_products \
        --methods uniform_augmentation --backbones BPR LightGCN SASRec \
        --seeds 1 --budget_frac 0.05 --device cpu

Synthetic ratings use the training median. Timestamps stay within each user's
training period. Both conventions match random_add, including its bounded
rejection sampler. An unfillable budget fails instead of saving a partial run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from contract import (  # noqa: E402
    ITEM, add_standard_args, heldout_pairs, load_inputs, write_outputs,
)
from intervene import random_add  # noqa: E402


def apply(
    train: pd.DataFrame,
    stats: pd.DataFrame,
    budget: int,
    rng: np.random.Generator,
    *,
    heldout: set[tuple[str, str]],
) -> pd.DataFrame:
    """Add exactly budget unique pairs, or fail without producing an output."""
    if budget < 0:
        raise ValueError("budget must be nonnegative")
    edited = random_add(train, budget, stats[ITEM].unique(), rng, heldout=heldout)
    actual = len(edited) - len(train)
    if actual != budget:
        raise ValueError(
            f"Requested {budget} additions but sampled only {actual} distinct "
            "eligible pairs. The catalogue may be exhausted or too dense for "
            "the bounded rejection sampler; no partial output was saved."
        )
    return edited


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_standard_args(parser)
    args = parser.parse_args()
    train, stats, budget = load_inputs(args)
    edited = apply(
        train, stats, budget, np.random.default_rng(args.seed),
        heldout=heldout_pairs(args.data),
    )
    write_outputs(
        args, train=train, edited=edited,
        method="uniform_augmentation", direction="add",
        extra={
            "sampling": "uniform_unseen_user_item_pairs_without_replacement",
            "equivalent_control": "random_add",
        },
    )


if __name__ == "__main__":
    main()
