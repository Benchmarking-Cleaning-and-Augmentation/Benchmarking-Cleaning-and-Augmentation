"""Collect the consensus edit experiment over seeds 1 to 3, LightGCN only.

The teacher of the consensus edit is the unchanged-data LightGCN, so the
three-seed comparison is run on LightGCN (BPR and SASRec were stopped after
seed 1). Table names: consensus_drop = "LLaRD+GCN head drop", teacher_tail_add =
"LLaRD+GCN tail add", consensus_swap = "LLaRD+GCN head-to-tail swap" (the
code and file names keep the original method names). For every dataset and
method it reports the @20 metrics as the mean
and standard deviation over seeds, and the change vs the baseline of the same
seed in percent (mean and standard deviation of the per-seed change).

ML-1M is scored with the original train plus valid as the history mask for
every condition (llard/analysis/fixed_mask_eval.py, see the eval mask note in
llard/analysis/fixed_mask_eval.py). On ML-1M the official numbers mask the
edited train, which inflates addition methods and penalises removal methods.
On the Amazon datasets one test item per user makes the difference negligible
(checked on Video Games), so the official result files are used there. The
edited-mask rows of the fixed-mask files are checked against the official
numbers.

    python llard/analysis/consensus_collect_3seed.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "consensus"
DATASETS = {
    "ml1m": "ML-1M",
    "amazon_video_games": "Video Games",
    "amazon_cds_and_vinyl": "CDs and Vinyl",
    "amazon_baby_products": "Baby Products",
}
METHODS = {
    "baseline": "Baseline",
    "llard_head_drop": "LLaRD head drop",
    "head_random_drop": "Head random drop",
    "consensus_drop": "LLaRD+GCN head drop",
    "teacher_tail_add": "LLaRD+GCN tail add",
    "consensus_swap": "LLaRD+GCN head-to-tail swap",
}
METRICS = ["recall@20", "ndcg@20", "tail_recall@20", "aplt@20", "coverage@20", "gini@20", "arp@20"]
NAMES = ["Recall", "NDCG", "Tail-Recall", "APLT", "Coverage", "Gini", "ARP"]
SEEDS = [1, 2, 3]
BACKBONE = "LightGCN"
ML_FILES = ["fixed_mask_ml1m.csv", "fixed_mask_ml1m_lightgcn_s23.csv"]


def official(ds: str, method: str, seed: int):
    f = ROOT / "results" / ds / f"grid-{method}-{BACKBONE}-s{seed}.csv"
    return pd.read_csv(f).iloc[-1] if f.exists() else None


def main() -> None:
    fixed = pd.concat([pd.read_csv(OUT / f) for f in ML_FILES], ignore_index=True)
    fixed = fixed.drop_duplicates(["run", "mask"], keep="last").set_index(["run", "mask"])

    rows, worst = [], 0.0
    for ds in DATASETS:
        for m in METHODS:
            for s in SEEDS:
                off = official(ds, m, s)
                if off is None:
                    continue
                r = off
                if ds == "ml1m":
                    run = f"{m}-{'0' if m == 'baseline' else '5pct'}-{BACKBONE}-s{s}"
                    r = fixed.loc[(run, "original")]
                    worst = max(worst, abs(fixed.loc[(run, "edited"), "recall@20"] - off["recall@20"]))
                rows.append({"dataset": ds, "method": m, "seed": s, **{k: float(r[k]) for k in METRICS}})
    df = pd.DataFrame(rows)
    base = df[df.method == "baseline"].set_index(["dataset", "seed"])
    for k in METRICS:
        df[f"d_{k}"] = [100 * (r[k] / base.loc[(r.dataset, r.seed), k] - 1) for _, r in df.iterrows()]
    df.to_csv(OUT / "lightgcn_3seed_runs.csv", index=False)

    agg = df.groupby(["dataset", "method"]).agg(
        n=("seed", "count"), **{f"{c}_{f}": (c, f) for c in METRICS + [f"d_{k}" for k in METRICS] for f in ("mean", "std")}
    ).reset_index()
    agg.to_csv(OUT / "lightgcn_3seed_summary.csv", index=False)

    lines = ["# LLaRD+GCN data edit, LightGCN, seeds 1 to 3", "",
             "@20 on test. Change vs the unchanged-data baseline of the same seed, in percent, mean ± std over seeds.",
             "ML-1M: original train plus valid as history mask for every condition. Amazon: official numbers.",
             f"Edited-mask re-score vs official Recall on ML-1M: largest difference {worst:.1e}.", ""]
    for ds, dname in DATASETS.items():
        lines += [f"## {dname}", "", "| Method | seeds | " + " | ".join(NAMES) + " |",
                  "| --- | --- | " + " | ".join("---" for _ in NAMES) + " |"]
        for m, mname in METHODS.items():
            r = agg[(agg.dataset == ds) & (agg.method == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            cells = []
            for k in METRICS:
                if m == "baseline":
                    fmt = ".1f" if k == "arp@20" else ".4f"
                    cells.append(f"{r[f'{k}_mean']:{fmt}} ± {r[f'{k}_std']:{fmt}}")
                else:
                    cells.append(f"{r[f'd_{k}_mean']:+.1f} ± {r[f'd_{k}_std']:.1f}")
            lines.append(f"| {mname} | {int(r.n)} | " + " | ".join(cells) + " |")
        lines.append("")
    (OUT / "lightgcn_3seed_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
