"""Copy this file to start your own method. It runs as it stands.

    cp src/interventions/_template.py src/interventions/<your_method>.py

Then change three things: the method name passed to ``write_outputs``, the
``direction``, and the body of ``apply``. Everything else can stay.

Run it exactly like the built-in controls::

    python src/interventions/<your_method>.py \
        --data data/ml1m --out runs/<your_method>_K5pct_seed1 \
        --budget_frac 0.05 --seed 1

What this template actually does, so you can see the contract working: it drops
the interactions on the least popular items first, up to the budget. That is a
deliberately bad cleaning rule, which makes it useful as a sanity check. It
should score *worse* on the tail than random deletion. If your real method ever
scores like this one, something is inverted.

Rules your method has to keep:

1. Read only ``train.csv``. Never touch ``valid.csv`` or ``test.csv``.
2. Take the edit budget from ``--budget`` or ``--budget_frac`` and respect it.
3. Read popularity from ``item_stats.csv`` if you need it, never recompute it
   from the training file you are about to change.
4. Be deterministic given ``--seed``.
5. Write your outputs with ``write_outputs``, not by hand.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from contract import (  # noqa: E402
    #ITEM,
    add_standard_args,
    load_inputs,
    #popularity,
    write_outputs,
)


# --------------------------------------------------------------------------- #
# Replace this function with your method
# --------------------------------------------------------------------------- #

def apply(
    train: pd.DataFrame,
    stats: pd.DataFrame,
    budget: int,
    rng: np.random.Generator,
) -> pd.DataFrame:

    if not 0 <= budget <= len(train):
        raise ValueError(
            f"budget은 0~{len(train)} 사이: {budget}"
        )

    if budget == 0:
        return train.copy()

    positions = rng.permutation(len(train))

    drop_positions = positions[:budget]

    keep = np.ones(len(train), dtype=bool)
    keep[drop_positions] = False

    edited = train.iloc[keep].reset_index(drop=True)

    assert len(train) - len(edited) == budget

    return edited
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_standard_args(parser)
    # Add your own options here, for example:
    # parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    train, stats, budget = load_inputs(args)
    rng = np.random.default_rng(args.seed)

    edited = apply(train, stats, budget, rng)

    write_outputs(
        args,
        train=train,
        edited=edited,
        method="uniform_prune",  # <- your method's name
        direction="remove",  # <- "add", "remove", or "both"
      #  extra={"note": "template example, not a real method"},
    )


if __name__ == "__main__":
    main()
