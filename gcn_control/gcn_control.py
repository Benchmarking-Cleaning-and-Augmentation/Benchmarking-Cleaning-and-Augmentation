"""GCN-only control vs LLaRD+GCN consensus: same removal count, same seed baseline, same pipeline.

    BC_ROOT=../repo-coserec ../.recsys/bin/python gcn_control.py   -> gcn_control.csv, gcn_control_raw.csv, GCN_CONTROL.md

Rows = (dataset, direction, budget, seed). For each, the consensus run (LLaRD tier 0 AND teacher_pct<0.5) and the
gcn run (teacher_pct<0.5 only, count matched) are scored with the original train+valid mask (bc_fixed_mask) and
reported as % change vs the unchanged-data LightGCN baseline of the same seed. Overlap = share of the consensus
removal set that the gcn rule also removes (drop runs; swap runs reuse the same removal set).
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BC_ROOT", HERE.parent / "repo-coserec"))
LABEL = {"ml1m": "ML-1M", "amazon_video_games": "Video Games", "amazon_baby_products": "Baby", "amazon_cds_and_vinyl": "CDs"}
# (consensus budget tag, gcn budget tag) pairs with matched removal counts
PAIRS = {"ml1m": [("0.05", "0.03788")], "amazon_video_games": [("0.05", "0.05")],
         "amazon_baby_products": [("0.05", "0.03801"), ("0.025", "0.025")], "amazon_cds_and_vinyl": [("0.05", "0.05")]}
METRICS = ["recall@20", "ndcg@20", "tail_recall@20", "coverage@20", "aplt@20"]
SHORT = {"recall@20": "Recall", "ndcg@20": "NDCG", "tail_recall@20": "TailRec", "coverage@20": "Cov", "aplt@20": "APLT"}
SEEDS = (1, 2, 3)


def fixed_mask():
    frames = [pd.read_csv(p) for p in sorted((ROOT / "results" / "bc_fixed_mask").glob("*.csv"))]
    fm = pd.concat(frames, ignore_index=True)
    return fm[fm["mask"] == "original"].drop_duplicates("run", keep="last").set_index("run")


def edges(path):
    df = pd.read_csv(path, usecols=["user_id", "item_id"], dtype=str)
    return set(zip(df.user_id, df.item_id))


def overlap(ds, cb, gb, seed):
    """|removed_consensus ∩ removed_gcn| / |removed_consensus| using the drop runs."""
    orig = ROOT / "data" / ds / "train.csv"
    a = ROOT / "runs" / f"bc_{ds}-consensus_drop-b{cb}-r1-s{seed}" / "train_edited.csv"
    b = ROOT / "runs" / f"bc_{ds}-gcn_drop-b{gb}-r1-s{seed}" / "train_edited.csv"
    if not (a.exists() and b.exists()):
        return np.nan
    o, ea, eb = edges(orig), edges(a), edges(b)
    ra, rb = o - ea, o - eb
    return len(ra & rb) / len(ra)


def main():
    fm = fixed_mask()
    rows = []
    for ds, pairs in PAIRS.items():
        for cb, gb in pairs:
            for seed in SEEDS:
                base = f"{ds}-baseline-LightGCN-s{seed}"
                if base not in fm.index:
                    continue
                ov = overlap(ds, cb, gb, seed)
                for direction in ("drop", "swap"):
                    for who, tag, b in (("consensus", "consensus", cb), ("gcn", "gcn", gb)):
                        run = f"bc_{ds}-{tag}_{direction}-b{b}-r1-s{seed}"
                        r = {"dataset": LABEL[ds], "direction": direction, "budget": cb, "seed": seed, "who": who,
                             "run": run, "trained": run in fm.index, "overlap": ov}
                        if run in fm.index:
                            for m in METRICS:
                                r[SHORT[m]] = float(fm.loc[run, m])
                                r[SHORT[m] + " %"] = 100 * (float(fm.loc[run, m]) / float(fm.loc[base, m]) - 1)
                        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "gcn_control.csv", index=False)

    out = ["# GCN-only control vs LLaRD+GCN consensus (LightGCN, original mask)", "",
           "% change vs the same-seed unchanged-data LightGCN baseline. `consensus` = remove head interaction if LLaRD tier 0 AND "
           "teacher_pct<0.5; `gcn` = teacher_pct<0.5 only, removal count matched to the consensus run. swap adds the same number of "
           "teacher-top tail items per user. overlap = share of the consensus removal set also removed by the gcn rule.", ""]
    for ds in LABEL.values():
        g = df[df.dataset == ds]
        if g.empty:
            continue
        out += [f"## {ds}", ""]
        for (direction, budget), gg in g.groupby(["direction", "budget"], sort=False):
            ov = gg.overlap.dropna()
            out += [f"### {direction}, budget {budget}" + (f" (removal overlap {100 * ov.mean():.0f}%)" if len(ov) else ""), "",
                    "| seed | who | Recall % | NDCG % | TailRec % | Cov % | APLT % |", "| --- | --- | --- | --- | --- | --- | --- |"]
            for seed in SEEDS:
                for who in ("consensus", "gcn"):
                    r = gg[(gg.seed == seed) & (gg.who == who)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    if not r.trained:
                        out.append(f"| {seed} | {who} | (not finished) | | | | |")
                        continue
                    out.append(f"| {seed} | {who} | " + " | ".join(f"{r[SHORT[m] + ' %']:+.1f}" for m in METRICS) + " |")
            done = gg[gg.trained]
            for who in ("consensus", "gcn"):
                d = done[done.who == who]
                if len(d) >= 2:
                    cells = [f"{d[SHORT[m] + ' %'].mean():+.1f} ± {d[SHORT[m] + ' %'].std(ddof=0):.1f}" for m in METRICS]
                    out.append(f"| mean ({len(d)} seeds) | **{who}** | " + " | ".join(cells) + " |")
            # per-seed paired difference gcn − consensus
            both = [s for s in SEEDS if len(done[(done.seed == s)]) == 2]
            if both:
                diffs = {m: [float(done[(done.seed == s) & (done.who == "gcn")][SHORT[m] + " %"].iloc[0]
                                   - done[(done.seed == s) & (done.who == "consensus")][SHORT[m] + " %"].iloc[0]) for s in both]
                         for m in METRICS}
                out.append(f"| gcn − consensus ({len(both)} seeds) | | " + " | ".join(
                    f"{np.mean(v):+.1f} ± {np.std(v):.1f}" for v in diffs.values()) + " |")
            out.append("")
    out += raw_section(df, fm)
    (HERE / "GCN_CONTROL.md").write_text("\n".join(out))
    print("\n".join(out))


RAW_METRICS = ["recall@20", "ndcg@20", "tail_recall@20", "coverage@20", "aplt@20", "arp@20", "gini@20"]


def raw_section(df, fm):
    """Absolute metric values (original mask): baseline / consensus / gcn per seed and 3-seed mean ± std."""
    out = ["## 원래 숫자 (절대값, original mask, 같은 시드 baseline 포함)", "",
           "각 run의 Recall@20 / NDCG@20 / TailRecall@20 / Coverage@20 / APLT@20 / ARP@20 / Gini@20 절대값. "
           "mean 줄은 3시드 평균 ± 표준편차(ddof=0). baseline = 편집 없는 같은 시드 LightGCN.", ""]
    inv = {v: k for k, v in LABEL.items()}
    raw_rows = []
    for ds in LABEL.values():
        g = df[df.dataset == ds]
        if g.empty:
            continue
        out += [f"### {ds}", "", "| 편집 | budget | 조건 | seed | Recall | NDCG | TailRecall | Coverage | APLT | ARP | Gini |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        base_names = {s: f"{inv[ds]}-baseline-LightGCN-s{s}" for s in SEEDS}
        bl = fm.loc[[b for b in base_names.values() if b in fm.index], RAW_METRICS]
        for s, b in base_names.items():
            if b in fm.index:
                v = fm.loc[b, RAW_METRICS]
                out.append(f"| - | - | baseline | {s} | " + " | ".join(fmt(m, v[m]) for m in RAW_METRICS) + " |")
                raw_rows.append({"dataset": ds, "direction": "-", "budget": "-", "who": "baseline", "seed": s, "run": b, **{m: float(v[m]) for m in RAW_METRICS}})
        if len(bl) >= 2:
            out.append(f"| - | - | **baseline mean** | {len(bl)} | " + " | ".join(f"{bl[m].mean():.4f} ± {bl[m].std(ddof=0):.4f}" if m != "arp@20" else f"{bl[m].mean():.1f} ± {bl[m].std(ddof=0):.1f}" for m in RAW_METRICS) + " |")
        for (direction, budget), gg in g.groupby(["direction", "budget"], sort=False):
            for who in ("consensus", "gcn"):
                d = gg[(gg.who == who) & gg.trained].sort_values("seed")
                for _, r in d.iterrows():
                    v = fm.loc[r.run, RAW_METRICS]
                    out.append(f"| {direction} | {budget} | {who} | {r.seed} | " + " | ".join(fmt(m, v[m]) for m in RAW_METRICS) + " |")
                    raw_rows.append({"dataset": ds, "direction": direction, "budget": budget, "who": who, "seed": r.seed, "run": r.run, **{m: float(v[m]) for m in RAW_METRICS}})
                if len(d) >= 2:
                    vals = fm.loc[d.run, RAW_METRICS]
                    out.append(f"| {direction} | {budget} | **{who} mean** | {len(d)} | " + " | ".join(
                        (f"{vals[m].mean():.4f} ± {vals[m].std(ddof=0):.4f}" if m != "arp@20" else f"{vals[m].mean():.1f} ± {vals[m].std(ddof=0):.1f}") for m in RAW_METRICS) + " |")
        out.append("")
    pd.DataFrame(raw_rows).to_csv(HERE / "gcn_control_raw.csv", index=False)
    return out


def fmt(m, v):
    return f"{v:.1f}" if m == "arp@20" else f"{v:.4f}"


if __name__ == "__main__":
    main()
