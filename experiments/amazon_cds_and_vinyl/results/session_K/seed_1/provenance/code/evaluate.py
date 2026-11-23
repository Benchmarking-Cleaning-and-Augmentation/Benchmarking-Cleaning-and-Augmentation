"""Score one run and append a single row to the shared results table.

This is the evaluation harness. It is the only place in the repository where a
metric is computed, so every condition is scored by identical code with an
identical yardstick.

What it guarantees
------------------
* Item popularity comes from item_stats.csv, which prepare_data.py measured on
  the training split before any intervention. It is never recomputed from the
  edited training file.
* The head / mid / tail partition comes from the same file.
* Catalog Coverage is divided by the full item universe, including items that no
  condition ever recommends.
* The ground truth is test.csv, which no intervention is allowed to touch.

Usage
-----
    python src/evaluate.py --data data/ml1m --run runs/baseline_bpr_seed1 \
        --results results/results.csv

    # several runs at once
    python src/evaluate.py --data data/ml1m --run runs/*_seed1 \
        --results results/results.csv

Expected input per run directory
-------------------------------
    topk.csv       columns user_id, rank, item_id  (rank starting at 1)
    manifest.json  written by intervene.py, extended by run_backbone.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from metrics import evaluate_run

USER = "user_id"
ITEM = "item_id"

# Item and user ids are tokens, not numbers. Reading them as strings keeps
# leading zeros (Amazon ASINs such as 0205616461 have them) and guarantees
# that every file in the pipeline agrees on how an id compares.
ID_DTYPE = {"user_id": str, "item_id": str}

# Manifest keys copied into the results table, in the order they should appear.
MANIFEST_COLUMNS = (
    "run_name",
    "method",
    "direction",
    "backbone",
    "seed",
    "budget_requested",
    "n_edits_actual",
    "n_train_before",
    "n_train_after",
    "epochs_configured",
    "best_epoch",
    "best_valid_score",
    # sequential backbones only; blank for BPR and LightGCN
    "max_item_list_length",
)


def load_substrate(data_dir: Path):
    """Load the fixed evaluation substrate: truth, popularity, universe, tail."""
    stats = pd.read_csv(data_dir / "item_stats.csv", dtype=ID_DTYPE)
    test = pd.read_csv(data_dir / "test.csv", dtype=ID_DTYPE)

    popularity = dict(zip(stats[ITEM], stats["train_count"]))
    universe = stats[ITEM].tolist()
    tail = set(stats.loc[stats["group"] == "tail", ITEM])
    truth = {
        user: set(group[ITEM]) for user, group in test.groupby(USER, sort=False)
    }
    return truth, popularity, universe, tail


def load_topk(run_dir: Path) -> dict:
    """Read a run's recommendation lists into {user: [item, ...]} by rank."""
    frame = pd.read_csv(run_dir / "topk.csv", dtype=ID_DTYPE)
    missing = {USER, "rank", ITEM} - set(frame.columns)
    if missing:
        raise SystemExit(
            f"{run_dir / 'topk.csv'} is missing column(s): {sorted(missing)}"
        )
    frame = frame.sort_values([USER, "rank"], kind="mergesort")
    return {
        user: group[ITEM].tolist()
        for user, group in frame.groupby(USER, sort=False)
    }


def score_one(data_dir: Path, run_dir: Path, ks, substrate) -> dict:
    truth, popularity, universe, tail = substrate
    topk = load_topk(run_dir)

    # Items outside the fixed universe would be invisible to Coverage and Gini
    # and would count as popularity zero in ARP, so the run would score as if
    # they had never been recommended. That can only happen if an intervention
    # invented an item id, which is a contract violation worth seeing.
    universe_set = set(universe)
    unknown = {
        item for items in topk.values() for item in items if item not in universe_set
    }
    if unknown:
        example = sorted(unknown)[:3]
        print(
            f"WARNING: {run_dir.name} recommends {len(unknown)} item(s) that are "
            f"not in item_stats.csv, for example {example}. They are excluded "
            f"from Coverage and Gini and counted as popularity zero in ARP. An "
            f"intervention must not introduce item ids that the original "
            f"dataset does not contain."
        )

    manifest_path = run_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    manifest.setdefault("run_name", run_dir.name)

    shortest = min((len(v) for v in topk.values()), default=0)
    if shortest < max(ks):
        raise SystemExit(
            f"{run_dir.name}: the shortest recommendation list has {shortest} "
            f"items but a cut-off of {max(ks)} was requested. Re-export top-K "
            f"with a larger K, or pass a smaller --ks."
        )

    row = {key: manifest.get(key) for key in MANIFEST_COLUMNS}
    row.update(evaluate_run(topk, truth, popularity, universe, tail, ks=ks))
    row["data_dir"] = str(data_dir.resolve())
    row["run_dir"] = str(run_dir.resolve())
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="directory produced by prepare_data.py")
    parser.add_argument("--run", required=True, nargs="+", help="one or more run directories")
    parser.add_argument("--results", default="results/results.csv")
    parser.add_argument("--ks", type=int, nargs="+", default=[10, 20, 50])
    args = parser.parse_args()

    data_dir = Path(args.data)
    ks = sorted(args.ks)

    # Read the substrate once rather than per run: scoring twenty runs would
    # otherwise reread a hundred thousand test rows twenty times.
    substrate = load_substrate(data_dir)
    rows = [score_one(data_dir, Path(run), ks, substrate) for run in args.run]
    new = pd.DataFrame(rows)

    results_path = Path(args.results)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    if results_path.exists():
        old = pd.read_csv(results_path)
        combined = pd.concat([old, new], ignore_index=True)
        combined = combined.drop_duplicates(subset=["run_dir"], keep="last")
    else:
        combined = new
    combined.to_csv(results_path, index=False)

    display = ["run_name", "backbone", "method", "seed"] + [
        col
        for k in ks
        for col in (
            f"recall@{k}",
            f"ndcg@{k}",
            f"arp@{k}",
            f"gini@{k}",
            f"coverage@{k}",
            f"tail_recall@{k}",
        )
    ]
    display = [c for c in display if c in new.columns]
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(new[display].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nappended to {results_path.resolve()} ({len(combined)} rows total)")


if __name__ == "__main__":
    main()
