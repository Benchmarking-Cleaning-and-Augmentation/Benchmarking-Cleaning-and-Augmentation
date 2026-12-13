"""Relative change of every condition versus the unchanged-data baseline.

Reads one or more score files and prints (or writes) a Markdown table of the
@K metrics, averaged over seeds, as the percentage change of the method mean
over the baseline mean of the same backbone and seeds:

    change = 100 * (mean_method / mean_baseline - 1)

Accepted inputs (columns are detected automatically):

    analysis/fixed_mask_eval.py output   dataset, run, mask, <metric>@K ...
    run_grid.py results file             run_name or method/backbone/seed, <metric>@K ...

Run names follow run_grid.py: <method>-<budget tag>-<backbone>-s<seed>.

    python analysis/summarize.py --scores results/ml1m/original_mask.csv --out results/ml1m/summary.md
    python analysis/summarize.py --scores results/amazon_baby_products/*.csv --mask none
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

METRICS = ["recall", "ndcg", "tail_recall", "aplt", "arp", "coverage", "gini"]
LOWER_IS_BETTER = {"arp", "gini"}
RUN = re.compile(r"^(?P<method>.+?)-(?P<tag>[^-]+)-(?P<backbone>BPR|LightGCN|SASRec)-s(?P<seed>\d+)$")


def load(paths: list[str], mask: str) -> pd.DataFrame:
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        if "mask" in df.columns and mask != "none":
            df = df[df["mask"] == mask]
        name = "run" if "run" in df.columns else "run_name" if "run_name" in df.columns else None
        if name is not None:
            parts = df[name].astype(str).str.extract(RUN)
            for col in ("method", "backbone", "seed"):
                if col not in df.columns or df[col].isna().all():
                    df[col] = parts[col]
            df["run"] = df[name]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["method", "backbone", "seed"])
    df["seed"] = df["seed"].astype(int)
    # A run re-scored or re-run later wins over an earlier row.
    return df.drop_duplicates(["method", "backbone", "seed"], keep="last")


def summarize(df: pd.DataFrame, k: int) -> pd.DataFrame:
    cols = [f"{m}@{k}" for m in METRICS if f"{m}@{k}" in df.columns]
    rows = []
    for (backbone, method), g in df.groupby(["backbone", "method"]):
        if method == "baseline":
            continue
        base = df[(df.backbone == backbone) & (df.method == "baseline") & (df.seed.isin(g.seed))]
        if base.empty:
            continue
        row = {"backbone": backbone, "method": method, "seeds": int(g.seed.nunique())}
        for c in cols:
            row[c] = 100 * (g[c].mean() / base[c].mean() - 1)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["backbone", "method"]) if rows else pd.DataFrame()


def markdown(table: pd.DataFrame, base: pd.DataFrame, k: int) -> str:
    cols = [c for c in table.columns if "@" in c]
    head = ["Method", "Backbone", "Seeds"] + [c.replace(f"@{k}", "") + (" ↓" if c.split("@")[0] in LOWER_IS_BETTER else " ↑") for c in cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, b in base.iterrows():
        vals = [f"{b[c]:.1f}" if c.startswith("arp") else f"{b[c]:.4f}" for c in cols]
        lines.append(f"| baseline (value) | {b.backbone} | {int(b.seeds)} | " + " | ".join(vals) + " |")
    for _, r in table.iterrows():
        lines.append(f"| {r.method} | {r.backbone} | {r.seeds} | " + " | ".join(f"{r[c]:+.1f}" for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True, help="score csv files")
    ap.add_argument("--mask", default="original", help="which rows of a fixed-mask file to use (original, edited or none)")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--out", default=None, help="write the Markdown table here")
    a = ap.parse_args()

    df = load(a.scores, a.mask)
    table = summarize(df, a.k)
    cols = [f"{m}@{a.k}" for m in METRICS if f"{m}@{a.k}" in df.columns]
    base = df[df.method == "baseline"].groupby("backbone").agg(seeds=("seed", "nunique"), **{c: (c, "mean") for c in cols}).reset_index()
    text = "Change (%) versus the unchanged-data baseline, mean over seeds.\n\n" + markdown(table, base, a.k)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
