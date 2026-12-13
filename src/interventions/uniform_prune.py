"""Uniform random pruning: delete a uniformly random subset of training interactions.

The domain-agnostic cleaning control ("Random -5%"). Every training interaction
has the same chance to be removed, whatever its item's popularity, so the edit
tells how much a cleaning rule gains over deleting the same number of
interactions blindly.

    python src/interventions/uniform_prune.py \
        --data data/ml1m --out runs/uniform_prune-s1 --budget_frac 0.05 --seed 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from contract import add_standard_args, load_inputs, write_outputs  # noqa: E402


def apply(train: pd.DataFrame, stats: pd.DataFrame, budget: int, rng: np.random.Generator) -> pd.DataFrame:
    """``train`` without ``budget`` rows drawn uniformly at random."""
    if not 0 <= budget <= len(train):
        raise ValueError(f"budget must be between 0 and {len(train)}, got {budget}")
    if budget == 0:
        return train.copy()
    drop_positions = rng.permutation(len(train))[:budget]
    keep = np.ones(len(train), dtype=bool)
    keep[drop_positions] = False
    edited = train.iloc[keep].reset_index(drop=True)
    assert len(train) - len(edited) == budget
    return edited


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_standard_args(parser)
    args = parser.parse_args()

    train, stats, budget = load_inputs(args)
    rng = np.random.default_rng(args.seed)
    edited = apply(train, stats, budget, rng)
    write_outputs(args, train=train, edited=edited, method="uniform_prune", direction="remove")


if __name__ == "__main__":
    main()
