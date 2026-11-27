"""Collect every team result on the LightGCN backbone into the paper tables.

One row per (dataset, method): the number of seeds, the seed mean of each @20
metric, the seed mean of the matched baseline, and the change in percent
(mean of the method over the mean of its baseline, minus one). Each method is
compared with the unchanged-data LightGCN of the same pipeline and seeds:

    source                     methods                                   baseline
    bonwoo (this branch)       llard_head_drop, head_random_drop,        own baseline runs
                               consensus_drop, teacher_tail_add,
                               consensus_swap
    youngmin (Baby Products)   uniform_prune, random_add,                youngmin baseline
                               coserec (insert only)
    yeji (CDs and Vinyl)       uniform_prune, random_add (seeds 1-3),    yeji baseline
                               coserec insert (seed 1)
    esther (LLMRec)            llmrec                                    team RecBole LightGCN
    bonwoo, seed 1 (paper)     random_add, uniform_prune, coserec_insert bonwoo seed-1 baseline
                               on ML-1M and Video Games
    (repeat_add is collected but not shown in the paper tables.)

History mask. ML-1M has 16.5 test items per user, and the team export masks
the EDITED train, which favours additions and penalises removals (see
llard/analysis/fixed_mask_eval.py). The bonwoo ML-1M runs are therefore
re-scored with the ORIGINAL train plus valid as mask. LLMRec never edits the
train file and masks the original train plus valid by construction; its lists
were re-scored with src/metrics.py (llard/results/paper/inputs/llmrec_*_rescored.csv)
and reproduce Esther's numbers. On the Amazon datasets (one test item per
user) the two masks differ by about 0.1 % of Recall (checked on Video Games and
on the Baby Products uniform pruning lists), so official numbers are used. The
seed-1 ML-1M cells of the progress report (random pruning, CoSeRec Insert)
could not be re-scored (no lists, and the CoSeRec checkpoint does not load
with a regenerated edit), so they were trained again with seed 1 and
re-scored. CoSeRec Insert+Substitute is no longer reported.

    python llard/analysis/paper_collect.py [--paper ../../DS535-AX512-2026F-Team-8]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "llard" / "results"
INP = RES / "paper" / "inputs"
OUT = RES / "paper"

DATASETS = ["ml1m", "amazon_video_games", "amazon_cds_and_vinyl", "amazon_baby_products"]
DNAME = {"ml1m": "MovieLens-1M", "amazon_video_games": "Video Games",
         "amazon_cds_and_vinyl": "CDs and Vinyl", "amazon_baby_products": "Baby Products"}
METRICS = ["recall@20", "ndcg@20", "tail_recall@20", "aplt@20", "coverage@20", "gini@20", "arp@20"]

# Table order, group and label. "(Ours)" marks the LLaRD+GCN data edits.
METHODS = [
    ("uniform_prune", "remove", r"Random $-5\%$"),
    ("head_random_drop", "remove", "Head random drop"),
    ("llard_head_drop", "remove", "LLaRD head drop"),
    ("consensus_drop", "remove", r"LLaRD+GCN head drop \textbf{(Ours)}"),
    ("random_add", "add", r"Random add $+5\%$"),
    ("coserec_insert", "add", "CoSeRec (Insert)"),
    ("llmrec", "add", r"LLMRec$^\dagger$"),
    ("teacher_tail_add", "add", r"LLaRD+GCN tail add \textbf{(Ours)}"),
    ("consensus_swap", "both", r"LLaRD+GCN head-to-tail swap \textbf{(Ours)}"),
]


def seed_rows() -> pd.DataFrame:
    """Per-seed metrics of every method and of its own baseline (column 'source')."""
    rows = []

    def add(ds, method, seed, source, rec, note=""):
        rows.append({"dataset": ds, "method": method, "seed": int(seed), "source": source, "note": note,
                     **{k: float(rec[k]) if k in rec and pd.notna(rec[k]) else float("nan") for k in METRICS}})

    # bonwoo: ML-1M original-mask re-scores, Amazon official (consensus_collect_3seed.py)
    mine = pd.read_csv(RES / "consensus" / "lightgcn_3seed_runs.csv")
    for _, r in mine.iterrows():
        add(r.dataset, r.method, r.seed, "bonwoo", r)

    # youngmin, Baby Products (CoSeRec there is insert only, sub_frac 0)
    for m in ["baseline", "uniform_prune", "random_add", "repeat_add", "coserec"]:
        for s in (1, 2, 3):
            r = pd.read_csv(INP / "baby" / f"{m}-s{s}.metrics.csv").iloc[0]
            add("amazon_baby_products", "coserec_insert" if m == "coserec" else m, s, "youngmin", r)

    # yeji, CDs and Vinyl
    for f in ["session_A", "session_B", "session_C", "session_D", "session_E", "session_F"]:
        df = pd.read_csv(INP / "cds" / f"{f}.csv")
        df = df[df.backbone == "LightGCN"]
        for _, r in df.iterrows():
            m = {"coserec": "coserec_insert"}.get(r.method, r.method)
            if m == "random_drop":  # the team's random deletion, same rule as uniform_prune
                continue
            add("amazon_cds_and_vinyl", m, r.seed, "yeji", r)

    # esther, LLMRec vs the team RecBole LightGCN of the same split
    team = pd.read_csv(INP / "llmrec_team_lightgcn.csv")
    name = {"ml1m": "ml1m", "amazon_video_games": "amazon_video_games",
            "amazon_cds_and_vinyl": "amazon_cds_and_vinyl", "amazon_baby_products": "amazon_baby_products"}
    for _, r in team.iterrows():
        ds = r.run_name.split("-baseline")[0]
        if ds in name:
            add(ds, "baseline", r.seed, "esther", r)
    resc = pd.read_csv(INP / "llmrec_mlvg_rescored.csv")
    for _, r in resc[resc.method == "llmrec"].iterrows():
        add(r.dataset, "llmrec", r.seed, "esther", r)
    # Baby and CDs: Esther's 3-seed means (same metric code, checked on seed 1)
    # and APLT from the seed-1 list, entered as one pseudo-seed row.
    s1 = pd.read_csv(INP / "llmrec_s1_rescored.csv").drop_duplicates(["dataset", "run"])
    key = {"Recall@20": "recall@20", "NDCG@20": "ndcg@20", "ARP@20": "arp@20", "Gini@20": "gini@20",
           "Coverage@20": "coverage@20", "TailRecall@20": "tail_recall@20"}
    for ds, f, k in [("amazon_baby_products", "llmrec_baby_seeds_summary.json", "baby"),
                     ("amazon_cds_and_vinyl", "llmrec_cds_seeds_summary.json", "cds")]:
        summ = json.loads((INP / f).read_text())[k]["LLMRec"]
        rec = {key[a]: v[0] for a, v in summ.items() if a in key}
        rec["aplt@20"] = s1[(s1.dataset == ds) & (s1.run == "llmrec-lightgcn-s1")]["aplt@20"].iloc[0]
        add(ds, "llmrec", 0, "esther", rec, note="3-seed mean, APLT seed 1")

    # bonwoo, seed-1 runs added for the paper (llard/scripts/paper_extra.sbatch):
    # ML-1M random_add, uniform_prune, coserec_insert re-scored with the original
    # mask, Video Games random_add official. Compared with the bonwoo seed-1 baseline.
    extra = INP / "bonwoo_extra"
    f = extra / "fixed_mask_ml1m_paper_extra.csv"
    if f.exists():
        fm = pd.read_csv(f)
        for _, r in fm[fm["mask"] == "original"].drop_duplicates("run", keep="last").iterrows():
            add("ml1m", r.run.split("-")[0], 1, "bonwoo", r)
    for f in sorted(extra.glob("amazon_*__grid-*.csv")):
        ds, name = f.name.split("__")
        add(ds, name.split("-")[1], 1, "bonwoo", pd.read_csv(f).iloc[-1])
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (ds, source, method), g in df[df.method != "baseline"].groupby(["dataset", "source", "method"]):
        base = df[(df.dataset == ds) & (df.source == source) & (df.method == "baseline")]
        if source == "esther" and method == "llmrec" and (g.seed == 0).any():
            b = base[METRICS].mean()  # 3-seed mean vs 3-seed mean, APLT seed 1 vs seed 1
            b["aplt@20"] = base[base.seed == 1]["aplt@20"].iloc[0]
            n = 3
        else:
            b = base[base.seed.isin(g.seed)][METRICS].mean()
            n = g.seed.nunique()
        m = g[METRICS].mean()
        row = {"dataset": ds, "method": method, "source": source, "seeds": n, "note": g.note.iloc[0]}
        row.update({k: m[k] for k in METRICS})
        row.update({f"base_{k}": b[k] for k in METRICS})
        row.update({f"d_{k}": 100 * (m[k] / b[k] - 1) for k in METRICS})
        out.append(row)
    s = pd.DataFrame(out)
    # Recall / Tail-Recall changes that exist only in the progress report (seed 1),
    # used only where no run of our own exists (Video Games random pruning and CoSeRec).
    rep = pd.read_csv(INP / "progress_report_table2.csv")
    have = set(zip(s.dataset, s.method))
    for _, r in rep.iterrows():
        if r.method in ("uniform_prune", "coserec_insert") and (r.dataset, r.method) not in have:
            s = pd.concat([s, pd.DataFrame([{
                "dataset": r.dataset, "method": r.method, "source": "progress", "seeds": 1,
                "note": "seed 1, progress report, official mask",
                "d_recall@20": r.recall_relative_change_pct, "d_tail_recall@20": r.tail_recall_relative_change_pct}])],
                ignore_index=True)
    return s


def fmt(v, best=None, second=None):
    if pd.isna(v):
        return ""
    v = 0.0 if v == 0 else v  # no "-0.0"
    t = f"${v:+.1f}$" if v else "$0.0$"
    if best is not None and v == best:
        t = r"$\mathbf{" + f"{v:+.1f}" + "}$"
    elif second is not None and v == second:
        t = r"$\mathit{" + f"{v:+.1f}" + "}$"
    return t


def cell(s, ds, m, k, rank=None):
    r = s[(s.dataset == ds) & (s.method == m)]
    if r.empty or pd.isna(r.iloc[0].get(f"d_{k}")):
        return ""
    v = r.iloc[0][f"d_{k}"]
    return fmt(round(v, 1), *(rank or (None, None)))


def ranks(s, ds, k, lower_better=False):
    v = sorted({round(x, 1) for x in s[s.dataset == ds][f"d_{k}"].dropna()}, reverse=not lower_better)
    return (v[0] if v else None, v[1] if len(v) > 1 else None)


def table_main(s) -> str:
    lines = []
    group = None
    for m, g, label in METHODS:
        if group and g != group:
            lines.append(r"\midrule")
        group = g
        cells = [cell(s, ds, m, k, ranks(s, ds, k)) for ds in DATASETS for k in ("recall@20", "tail_recall@20")]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


SHARE = [("aplt@20", False), ("arp@20", True)]      # tail share
BREADTH = [("coverage@20", False), ("gini@20", True)]  # catalog breadth


def table_bias(s, metrics) -> str:
    lines = []
    base = []
    mine = s[s.source == "bonwoo"]
    for k, _ in metrics:
        for ds in DATASETS:
            b = mine[mine.dataset == ds][f"base_{k}"].iloc[0]
            base.append(f"{b:.1f}" if k == "arp@20" else f"{b:.3f}")
    lines.append(r"\textit{Baseline (value)} & " + " & ".join(base) + r" \\")
    lines.append(r"\midrule")
    group = None
    for m, g, label in METHODS:
        if group and g != group:
            lines.append(r"\midrule")
        group = g
        cells = [cell(s, ds, m, k, ranks(s, ds, k, low)) for k, low in metrics for ds in DATASETS]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", default=None, help="paper repo: also write tables/ and fig_plane_points.json there")
    a = ap.parse_args()
    df = seed_rows()
    s = summarise(df)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "lightgcn_seed_rows.csv", index=False)
    s.to_csv(OUT / "lightgcn_summary.csv", index=False)
    (OUT / "table_main_rows.tex").write_text(table_main(s))
    (OUT / "table_share_rows.tex").write_text(table_bias(s, SHARE))
    (OUT / "table_breadth_rows.tex").write_text(table_bias(s, BREADTH))
    (OUT / "table_bias_rows.tex").unlink(missing_ok=True)
    points = {m: {ds: [round(r["d_recall@20"], 1), round(r["d_tail_recall@20"], 1), int(r.seeds)]
                  for ds in DATASETS for _, r in s[(s.dataset == ds) & (s.method == m)].iterrows()}
              for m, _, _ in METHODS}
    (OUT / "fig_plane_points.json").write_text(json.dumps(points, indent=1))
    show = s[["dataset", "method", "source", "seeds"] + [f"d_{k}" for k in METRICS]].round(1)
    print(show.sort_values(["dataset", "method"]).to_string(index=False))
    if a.paper:
        p = Path(a.paper)
        (p / "tables").mkdir(exist_ok=True)
        for f in ("table_main_rows.tex", "table_share_rows.tex", "table_breadth_rows.tex"):
            (p / "tables" / f).write_text((OUT / f).read_text())
        (p / "fig_plane_points.json").write_text((OUT / "fig_plane_points.json").read_text())


if __name__ == "__main__":
    main()
