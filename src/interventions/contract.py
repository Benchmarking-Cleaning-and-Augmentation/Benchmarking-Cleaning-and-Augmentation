"""Shared helpers for intervention scripts, so every method writes the same files.

An intervention reads the training split and writes two files into its own run
directory. Those two files are the entire interface between a method and the
rest of the pipeline: ``run_backbone.py`` and ``evaluate.py`` read nothing else,
which is why four people can write four methods without reading one another's
code.

Use this module rather than writing the files by hand. It keeps the column
order, the manifest keys and the edit accounting identical across methods, and
it fails loudly when a method breaks the contract.

A method script looks like this, end to end::

    from contract import add_standard_args, load_inputs, write_outputs

    parser = argparse.ArgumentParser()
    add_standard_args(parser)
    parser.add_argument("--my_threshold", type=float, default=0.5)
    args = parser.parse_args()

    train, stats, budget = load_inputs(args)
    edited = my_method(train, stats, budget, seed=args.seed)
    write_outputs(args, train, edited, method="my_method", direction="remove")

See ``_template.py`` for a complete runnable example.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

USER = "user_id"
ITEM = "item_id"
RATING = "rating"
TIME = "timestamp"

# Item and user ids are tokens, not numbers. Reading them as strings keeps
# leading zeros (Amazon ASINs such as 0205616461 have them) and guarantees
# that every file in the pipeline agrees on how an id compares.
ID_DTYPE = {"user_id": str, "item_id": str}

COLUMNS = [USER, ITEM, RATING, TIME]
DIRECTIONS = ("add", "remove", "both", "none")

# Manifest keys write_outputs is responsible for. A method's own `extra` keys
# may not overwrite them.
RESERVED_KEYS = (
    "method",
    "direction",
    "budget_requested",
    "n_edits_actual",
    "n_train_before",
    "n_train_after",
    "seed",
    "data_dir",
)


def add_standard_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the arguments every intervention must accept.

    Keeping these identical is what lets ``run_grid.py`` call any method without
    knowing which one it is. A method may add its own arguments on top.
    """
    parser.add_argument(
        "--data", required=True, help="directory produced by prepare_data.py"
    )
    parser.add_argument("--out", required=True, help="output directory for this run")
    parser.add_argument(
        "--budget", type=int, default=None, help="absolute number of edits"
    )
    parser.add_argument(
        "--budget_frac",
        type=float,
        default=None,
        help="number of edits as a fraction of the training interactions",
    )
    parser.add_argument("--seed", type=int, default=1)
    return parser


def resolve_budget(n_train: int, budget: int | None, budget_frac: float | None) -> int:
    """Turn either an absolute or a relative budget into a count of edits."""
    if budget is not None and budget_frac is not None:
        raise SystemExit("pass either --budget or --budget_frac, not both")
    if budget is not None:
        return int(budget)
    if budget_frac is not None:
        return int(round(n_train * budget_frac))
    return 0


def load_inputs(args) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Read the training split and the fixed item statistics, and resolve the budget.

    Returns ``(train, item_stats, budget)``.

    ``item_stats`` carries the pre-intervention popularity counts and the
    head/tail partition. Read popularity from there if the method needs it, and
    never recompute it from the training file the method is about to modify: the
    yardstick has to stay still while the data moves.
    """
    data_dir = Path(args.data)
    train = pd.read_csv(data_dir / "train.csv", dtype=ID_DTYPE)
    stats = pd.read_csv(data_dir / "item_stats.csv", dtype=ID_DTYPE)
    budget = resolve_budget(len(train), args.budget, args.budget_frac)
    return train, stats, budget


def write_outputs(
    args,
    train: pd.DataFrame,
    edited: pd.DataFrame,
    method: str,
    direction: str,
    extra: dict | None = None,
) -> dict:
    """Write ``train_edited.csv`` and ``manifest.json``, and return the manifest.

    ``extra`` records anything specific to the method (its thresholds, which
    model generated the augmented interactions, how many candidates were
    rejected). Those keys are carried all the way through to the results table,
    so put anything there that a later analysis might want to group by.

    ``n_edits_actual`` is counted here rather than trusted from the caller. For a
    method that both adds and removes it is the total number of changed rows,
    which is what the matched budget comparison must use.
    """
    if direction not in DIRECTIONS:
        raise SystemExit(f"direction must be one of {DIRECTIONS}, got {direction!r}")

    missing = [c for c in COLUMNS if c not in edited.columns]
    if missing:
        raise SystemExit(
            f"{method}: train_edited is missing column(s) {missing}. "
            f"The contract is exactly {COLUMNS}."
        )

    # A method's own keys must not quietly replace the accounting this function
    # is responsible for. Letting extra carry "n_edits_actual" would mean the
    # matched budget comparison used a number the method reported about itself.
    if extra:
        clash = sorted(set(extra) & set(RESERVED_KEYS))
        if clash:
            raise SystemExit(
                f"{method}: extra may not contain {clash}; those are written by "
                f"write_outputs so that every method is accounted for the same "
                f"way. Rename them, for example to method_{clash[0]}."
            )

    # Catch an inverted implementation: a method that says it removes but whose
    # output grew, or a baseline that changed anything at all. These would
    # otherwise be read as real findings.
    grew = len(edited) - len(train)
    if direction == "remove" and grew > 0:
        raise SystemExit(
            f"{method}: direction is 'remove' but the training split grew by "
            f"{grew} rows."
        )
    if direction == "add" and grew < 0:
        raise SystemExit(
            f"{method}: direction is 'add' but the training split shrank by "
            f"{-grew} rows."
        )
    if direction == "none" and not train.reset_index(drop=True).equals(
        edited[COLUMNS].reset_index(drop=True)
    ):
        raise SystemExit(
            f"{method}: direction is 'none' but the training split changed. "
            f"A no-op condition is the reference point every other condition is "
            f"compared against, so it has to be identical."
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    edited = edited[COLUMNS]
    edited.to_csv(out_dir / "train_edited.csv", index=False)

    if direction == "both":
        before = set(map(tuple, train[[USER, ITEM]].to_numpy()))
        after = set(map(tuple, edited[[USER, ITEM]].to_numpy()))
        n_edits = len(before - after) + len(after - before)
    else:
        n_edits = abs(len(edited) - len(train))

    manifest = {
        "method": method,
        "direction": direction,
        "budget_requested": resolve_budget(
            len(train), args.budget, args.budget_frac
        ),
        "n_edits_actual": int(n_edits),
        "n_train_before": int(len(train)),
        "n_train_after": int(len(edited)),
        "seed": int(args.seed),
        "data_dir": str(Path(args.data).resolve()),
    }
    if extra:
        manifest.update(extra)

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    if manifest["budget_requested"] and n_edits != manifest["budget_requested"]:
        print(
            f"\nNOTE: asked for {manifest['budget_requested']} edits but applied "
            f"{n_edits}. The matched budget comparison uses n_edits_actual."
        )
    return manifest


def tail_items(stats: pd.DataFrame) -> set:
    """The tail partition, as fixed by prepare_data.py."""
    return set(stats.loc[stats["group"] == "tail", ITEM])


def popularity(stats: pd.DataFrame) -> dict:
    """Pre-intervention interaction count per item."""
    return dict(zip(stats[ITEM], stats["train_count"]))
