"""Merge the per-run results files of a dataset and average over seeds.

run_queue.py has every run_grid.py call write its own CSV under
results/<dataset>/ so parallel jobs never share a file. This stacks them (one
row per run directory, newest wins), then reports mean and std over seeds for
every (method, backbone).

    python llard/analysis/collect_results.py --dataset ml1m
writes
    results/<dataset>/all_runs.csv     one row per run
    results/<dataset>/summary.csv      mean/std over seeds
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SKIP = {"all_runs.csv", "summary.csv", "edge_popularity.csv", "edge_removal_by_group.csv"}
KEY_METRICS = ["recall@10", "ndcg@10", "recall@20", "ndcg@20", "arp@20", "gini@20",
               "coverage@20", "aplt@20", "tail_recall@20"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    folder = ROOT / "results" / args.dataset
    frames = [pd.read_csv(p) for p in sorted(folder.glob("*.csv")) if p.name not in SKIP]
    if not frames:
        raise SystemExit(f"no result files in {folder}")
    runs = pd.concat(frames, ignore_index=True).drop_duplicates("run_dir", keep="last")
    runs.to_csv(folder / "all_runs.csv", index=False)

    metrics = [m for m in KEY_METRICS if m in runs.columns]
    grouped = runs.groupby(["method", "backbone"], dropna=False)
    summary = grouped[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "n_seeds", grouped.size())
    summary = summary.reset_index()
    summary.to_csv(folder / "summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summary[["method", "backbone", "n_seeds"] + [f"{m}_mean" for m in metrics]].round(4).to_string(index=False))
    print(f"-> {folder / 'summary.csv'}")


if __name__ == "__main__":
    main()
