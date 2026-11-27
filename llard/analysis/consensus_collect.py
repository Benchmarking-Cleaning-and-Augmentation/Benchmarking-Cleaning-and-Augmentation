"""Collect the consensus edit experiment (seed 1) into one table.

Reads results/<ds>/grid-<method>-<backbone>-s1.csv for the baseline, the
earlier llard_head_drop and head_random_drop, and the three new conditions,
and writes results/consensus/summary_seed1.csv and summary_seed1.md with the
@20 metrics and their change vs the unchanged-data baseline in percent.

    python llard/analysis/consensus_collect.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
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
BACKBONES = ["BPR", "LightGCN", "SASRec"]
METRICS = ["recall@20", "ndcg@20", "tail_recall@20", "aplt@20", "coverage@20", "gini@20", "arp@20"]
NAMES = ["Recall", "NDCG", "Tail-Recall", "APLT", "Coverage", "Gini", "ARP"]
SEED = 1


def main() -> None:
    rows = []
    for ds in DATASETS:
        for m in METHODS:
            for b in BACKBONES:
                f = ROOT / "results" / ds / f"grid-{m}-{b}-s{SEED}.csv"
                if f.exists():
                    r = pd.read_csv(f).iloc[-1]
                    rows.append({"dataset": ds, "method": m, "backbone": b,
                                 "n_edits": r["n_edits_actual"], "n_train_after": r["n_train_after"],
                                 **{k: r[k] for k in METRICS}})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "consensus"
    out.mkdir(parents=True, exist_ok=True)
    base = df[df.method == "baseline"].set_index(["dataset", "backbone"])
    for k in METRICS:
        df[f"d_{k}"] = [
            100 * (r[k] / base.loc[(r.dataset, r.backbone), k] - 1) if (r.dataset, r.backbone) in base.index else None
            for _, r in df.iterrows()
        ]
    df.to_csv(out / "summary_seed1.csv", index=False)

    lines = ["# LLaRD+GCN data edit, seed 1", "",
             "@20 on test. Brackets: change vs the unchanged-data baseline of the same backbone, in percent.",
             "One seed: Recall differences of about 1 % are within seed noise.", ""]
    for ds, dname in DATASETS.items():
        for b in BACKBONES:
            sub = df[(df.dataset == ds) & (df.backbone == b)]
            if sub.empty:
                continue
            lines += [f"## {dname}, {b}", "", "| Method | edits | " + " | ".join(NAMES) + " |",
                      "| --- | --- | " + " | ".join("---" for _ in NAMES) + " |"]
            for m, mname in METHODS.items():
                r = sub[sub.method == m]
                if r.empty:
                    lines.append(f"| {mname} | missing |" + " |" * len(NAMES))
                    continue
                r = r.iloc[0]
                cells = []
                for k in METRICS:
                    v = f"{r[k]:.1f}" if k == "arp@20" else f"{r[k]:.4f}"
                    if m != "baseline" and pd.notna(r[f"d_{k}"]):
                        v += f" ({r[f'd_{k}']:+.1f})"
                    cells.append(v)
                lines.append(f"| {mname} | {int(r.n_edits)} | " + " | ".join(cells) + " |")
            lines.append("")
    new = df[df.method.isin(["consensus_swap", "consensus_drop", "teacher_tail_add"])]
    lines += ["## Status", "", f"New runs finished: {len(new)} of 24 (BPR and LightGCN, SASRec on hold)."]
    (out / "summary_seed1.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-3:]))


if __name__ == "__main__":
    main()
