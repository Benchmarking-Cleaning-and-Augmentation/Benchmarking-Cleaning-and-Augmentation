"""LaTeX tables of the head drop experiment, mean and std over seeds.

Reads results/<dataset>/all_runs.csv (run collect_results.py first) and writes

    head_drop_full.tex      one table* per dataset: backbone x method rows,
                            accuracy and popularity-bias metrics @20, mean +- std
    head_drop_summary.tex   relative change (%) vs. the baseline of the seed
                            means, Recall@20 and Tail-Recall@20, all datasets
    head_drop_summary.csv   the numbers behind both tables
    STATUS.md               how many seeds each cell has and which runs are missing

    python llard/analysis/make_tex_tables.py --out results/tex
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {
    "ml1m": "MovieLens-1M",
    "amazon_video_games": "Video Games",
    "amazon_cds_and_vinyl": "CDs and Vinyl",
    "amazon_baby_products": "Baby Products",
}
METHODS = {
    "baseline": "Baseline",
    "llard_head_drop": "LLaRD head drop",
    "head_random_drop": "Head random drop",
}
BACKBONES = ["BPR", "LightGCN", "SASRec"]
# column, header, higher is better, decimals
METRICS = [
    ("recall@20", "Recall", True, 4),
    ("ndcg@20", "NDCG", True, 4),
    ("arp@20", "ARP", False, 1),
    ("gini@20", "Gini", False, 3),
    ("coverage@20", "Coverage", True, 3),
    ("aplt@20", "APLT", True, 3),
    ("tail_recall@20", "Tail-Rec.", True, 4),
]
SEEDS = [1, 2, 3]


def load(dataset: str) -> pd.DataFrame:
    path = ROOT / "results" / dataset / "all_runs.csv"
    if not path.exists():
        return pd.DataFrame()
    runs = pd.read_csv(path)
    runs = runs[runs["method"].isin(METHODS) & runs["backbone"].isin(BACKBONES) & runs["seed"].isin(SEEDS)]
    return runs.drop_duplicates(["method", "backbone", "seed"], keep="last")


def cell(mean: float, std: float, decimals: int, bold: bool) -> str:
    body = f"{mean:.{decimals}f}"
    if bold:
        body = f"\\mathbf{{{body}}}"
    if pd.notna(std):
        body += f"_{{\\pm {std:.{decimals}f}}}"
    return f"${body}$"


def full_table(dataset: str, name: str, agg: pd.DataFrame) -> str:
    arrows = {True: "\\uparrow", False: "\\downarrow"}
    lines = [
        "\\begin{table*}[t]", "\\centering", "\\small",
        f"\\caption{{{name}: mean$_{{\\pm\\text{{std}}}}$ over seeds 1--3, @20, 5\\% edit budget. "
        "Arrows mark the desirable direction; \\textbf{bold} is the best value per backbone.}",
        f"\\label{{tab:headdrop-{dataset.replace('_', '-')}}}",
        "\\begin{tabular}{@{}ll" + "c" * len(METRICS) + "@{}}", "\\toprule",
        "Backbone & Method & " + " & ".join(f"{h}\\,${arrows[up]}$" for _, h, up, _ in METRICS) + " \\\\",
    ]
    for backbone in BACKBONES:
        block = agg[agg["backbone"] == backbone]
        if block.empty:
            continue
        lines.append("\\midrule")
        best = {m: (block[f"{m}_mean"].max() if up else block[f"{m}_mean"].min()) for m, _, up, _ in METRICS}
        first = True
        for method, label in METHODS.items():
            row = block[block["method"] == method]
            if row.empty:
                continue
            row = row.iloc[0]
            cells = [cell(row[f"{m}_mean"], row[f"{m}_std"], d, row[f"{m}_mean"] == best[m]) for m, _, _, d in METRICS]
            mark = "" if row["n_seeds"] == len(SEEDS) else f"$^{{({int(row['n_seeds'])})}}$"
            lines.append(f"{backbone if first else ''} & {label}{mark} & " + " & ".join(cells) + " \\\\")
            first = False
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(lines)


def summary_table(rel: pd.DataFrame) -> str:
    names = [DATASETS[d] for d in DATASETS if d in set(rel["dataset"])]
    keys = [d for d in DATASETS if d in set(rel["dataset"])]
    lines = [
        "\\begin{table*}[t]", "\\centering", "\\small",
        "\\caption{Relative change (\\%) versus the unchanged-data baseline (@20, 5\\% edit budget, "
        "means over seeds 1--3). Higher is better for both Recall and Tail-Recall. "
        "\\textbf{Bold} marks the better of the two cleaning rules.}",
        "\\label{tab:headdrop-summary}",
        "\\begin{tabular}{@{}ll" + "cc" * len(keys) + "@{}}", "\\toprule",
        " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for n in names) + " \\\\",
        "".join(f"\\cmidrule(lr){{{3 + 2 * k}-{4 + 2 * k}}}" for k in range(len(keys))),
        "Backbone & Method & " + " & ".join(["Recall & Tail-Rec."] * len(keys)) + " \\\\",
    ]
    for backbone in BACKBONES:
        lines.append("\\midrule")
        first = True
        for method in ("llard_head_drop", "head_random_drop"):
            cells = []
            for d in keys:
                for metric in ("recall@20", "tail_recall@20"):
                    sub = rel[(rel["dataset"] == d) & (rel["backbone"] == backbone)]
                    mine = sub.loc[sub["method"] == method, f"{metric}_rel"]
                    if mine.empty or pd.isna(mine.iloc[0]):
                        cells.append("--")
                        continue
                    value = mine.iloc[0]
                    both = sub.loc[sub["method"].isin(["llard_head_drop", "head_random_drop"]), f"{metric}_rel"]
                    text = f"{value:+.1f}"
                    cells.append(f"$\\mathbf{{{text}}}$" if value == both.max() else f"${text}$")
            lines.append(f"{backbone if first else ''} & {METHODS[method]} & " + " & ".join(cells) + " \\\\")
            first = False
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "results" / "tex"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    metric_cols = [m for m, _, _, _ in METRICS]
    tables, summaries, status = [], [], ["# Head drop experiment status", "",
                                         "| dataset | backbone | method | seeds done | missing seeds |", "|---|---|---|---|---|"]
    n_missing = 0
    for dataset, name in DATASETS.items():
        runs = load(dataset)
        for backbone in BACKBONES:
            for method in METHODS:
                have = sorted(runs.loc[(runs["backbone"] == backbone) & (runs["method"] == method), "seed"]) if len(runs) else []
                missing = [s for s in SEEDS if s not in have]
                n_missing += len(missing)
                status.append(f"| {name} | {backbone} | {METHODS[method]} | {len(have)} | {' '.join(map(str, missing)) or 'none'} |")
        if runs.empty:
            continue
        grouped = runs.groupby(["backbone", "method"])
        agg = grouped[metric_cols].agg(["mean", "std"])
        agg.columns = [f"{m}_{s}" for m, s in agg.columns]
        agg.insert(0, "n_seeds", grouped.size())
        agg = agg.reset_index()
        base = agg[agg["method"] == "baseline"].set_index("backbone")
        for m in metric_cols:
            ref = agg["backbone"].map(base[f"{m}_mean"]) if len(base) else float("nan")
            agg[f"{m}_rel"] = (agg[f"{m}_mean"] / ref - 1) * 100
        agg.insert(0, "dataset", dataset)
        summaries.append(agg)
        tables.append(full_table(dataset, name, agg))

    status.insert(2, f"Missing runs: {n_missing} of {len(DATASETS) * len(BACKBONES) * len(METHODS) * len(SEEDS)}.")
    status.insert(3, "")
    (out / "STATUS.md").write_text("\n".join(status) + "\n", encoding="utf-8")
    if not summaries:
        raise SystemExit("no results yet")
    rel = pd.concat(summaries, ignore_index=True)
    rel.to_csv(out / "head_drop_summary.csv", index=False)
    (out / "head_drop_full.tex").write_text("\n".join(tables), encoding="utf-8")
    (out / "head_drop_summary.tex").write_text(summary_table(rel), encoding="utf-8")
    print("\n".join(status[:3]))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
