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
    ITEM,
    add_standard_args,
    load_inputs,
    popularity,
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
    """Return the edited training split.

    Parameters
    ----------
    train
        The training interactions, columns user_id, item_id, rating, timestamp.
    stats
        item_stats.csv: one row per item in the catalogue, with the
        pre-intervention ``train_count`` and the ``group`` (head / tail, or
        head / mid / tail depending on how prepare_data.py was run).
    budget
        How many interactions this method is allowed to add or remove.
    rng
        Seeded generator. Use this for anything random so the run is
        reproducible.
    """
    if budget <= 0:
        return train.copy()

    # Order interactions by how unpopular their item is, then drop the first
    # `budget` of them. Ties broken by the generator so the rule is still
    # deterministic but not biased by row order.
    counts = popularity(stats)
    unpopularity = train[ITEM].map(counts).fillna(0).to_numpy()
    jitter = rng.random(len(train))
    order = np.lexsort((jitter, unpopularity))

    keep = np.ones(len(train), dtype=bool)
    keep[order[: min(budget, len(train))]] = False
    return train.iloc[keep].reset_index(drop=True)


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
        method="template_drop_unpopular",  # <- your method's name
        direction="remove",  # <- "add", "remove", or "both"
        extra={"note": "template example, not a real method"},
    )


if __name__ == "__main__":
    main()
