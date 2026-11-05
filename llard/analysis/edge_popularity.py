"""Who gets edited: popularity (and, on ML-1M, user groups) of removed and added edges.

Compares, against the original training graph,

    E_noise      edges the LLM flagged as noise in CoT Step 2
    E_interest   user-item edges the LLM added in Step 4 (original LLaRD model only)
    E_collab     user-user edges the LLM added in Step 3 (endpoint activity)
    removed:<run>  edges actually removed by a cleaning run (train.csv minus
                   train_edited.csv), e.g. llard_head_drop vs head_random_drop.
                   Their mean_pop should match: both remove the same number of
                   head edges, only the choice among them differs.

Item popularity is the pre-intervention train_count from item_stats.csv and the
head/tail split is the team's fixed one; nothing is recounted.

    python llard/analysis/edge_popularity.py --dataset ml1m \
        --runs runs/ml1m/llard_head_drop-5pct-BPR-s1 runs/ml1m/head_random_drop-5pct-BPR-s1
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ID_DTYPE = {"user_id": str, "item_id": str}


def describe(name: str, items: pd.Series, stats: pd.DataFrame, base_share: dict) -> dict:
    pop = items.map(stats["train_count"]).astype(float)
    quint = items.map(stats["pop_quintile"])
    share = quint.value_counts(normalize=True).reindex(range(1, 6), fill_value=0.0)
    row = {"set": name, "n_edges": int(len(items)), "mean_pop": pop.mean(), "median_pop": pop.median(),
           "head_share": float((items.map(stats["group"]) == "head").mean()) if len(items) else np.nan}
    for q in range(1, 6):
        row[f"Q{q}_share"] = share[q]
        row[f"Q{q}_lift"] = share[q] / base_share[q] if base_share[q] else np.nan
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--runs", nargs="*", default=[], help="cleaning run dirs with train_edited.csv")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    data = ROOT / "data" / args.dataset
    k = data / "llard"
    stats = pd.read_csv(data / "item_stats.csv", dtype=ID_DTYPE).set_index("item_id")
    # Item popularity quintiles, Q1 = the most popular 20% of items.
    stats["pop_quintile"] = pd.qcut(stats["pop_rank"], 5, labels=[1, 2, 3, 4, 5]).astype(int)
    train = pd.read_csv(data / "train.csv", dtype=ID_DTYPE)
    base_share = train["item_id"].map(stats["pop_quintile"]).value_counts(normalize=True).to_dict()

    rows = [describe("original_train", train["item_id"], stats, base_share)]
    edges = pd.read_csv(k / "edge_scores.csv", dtype=ID_DTYPE) if (k / "edge_scores.csv").exists() else None
    if edges is not None:
        rows.append(describe("E_noise (LLM step 2)", edges.loc[edges["noise"] == 1, "item_id"], stats, base_share))
        for label in ("Low", "Medium", "High"):
            rows.append(describe(f"rated {label} (step 1)", edges.loc[edges["label"] == label, "item_id"], stats, base_share))

    item_map = pd.read_csv(k / "item_map.csv", dtype={"item_id": str}) if (k / "item_map.csv").exists() else None
    user_map = pd.read_csv(k / "user_map.csv", dtype={"user_id": str}) if (k / "user_map.csv").exists() else None
    extra = {}
    if (k / "rel_k" / "aug_traindata.npy").exists() and item_map is not None:
        aug = np.load(k / "rel_k" / "aug_traindata.npy", allow_pickle=True).tolist()
        tr = np.load(k / "traindata.npy", allow_pickle=True).tolist()
        iid2str = item_map["item_id"].to_numpy()
        added = [iid2str[i] for u in aug for i in set(aug[u]) - set(tr.get(u, []))]
        rows.append(describe("E_interest (LLM step 4)", pd.Series(added, dtype=str), stats, base_share))
        uu = np.load(k / "rel_k" / "uu_data.npy", allow_pickle=True).tolist()
        degree = {u: len(v) for u, v in tr.items()}
        ends = [degree.get(v, 0) for vs in uu.values() for v in vs]
        extra["E_collab"] = {"n_edges": len(ends), "mean_activity_of_picked_user": float(np.mean(ends)) if ends else None,
                             "mean_activity_of_all_users": float(np.mean(list(degree.values())))}

    removed_by_run = {}
    for run in map(Path, args.runs):
        edited = run / "train_edited.csv"
        if not edited.exists():
            continue
        after = Counter(map(tuple, pd.read_csv(edited, dtype=ID_DTYPE)[["user_id", "item_id"]].to_numpy()))
        before = Counter(map(tuple, train[["user_id", "item_id"]].to_numpy()))
        gone = list((before - after).elements())
        removed = pd.DataFrame(gone, columns=["user_id", "item_id"])
        removed_by_run[run.name] = removed
        rows.append(describe(f"removed:{run.name}", removed["item_id"], stats, base_share))

    table = pd.DataFrame(rows)
    out = Path(args.out) if args.out else ROOT / "results" / args.dataset / "edge_popularity.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    # Which users lose edges: share of each group's training edges removed (ML-1M has demographics).
    demo_path = k / "demographics.csv"
    if demo_path.exists() and (removed_by_run or edges is not None):
        demo = pd.read_csv(demo_path, dtype={"user_id": str}).set_index("user_id")
        sets = dict(removed_by_run)
        if edges is not None:
            sets["E_noise"] = edges.loc[edges["noise"] == 1, ["user_id", "item_id"]]
        group_rows = []
        for attr in ("gender", "age_group"):
            base = train["user_id"].map(demo[attr]).value_counts()
            for name, frame in sets.items():
                got = frame["user_id"].map(demo[attr]).value_counts()
                for g in base.index:
                    group_rows.append({"set": name, "attribute": attr, "group": g,
                                       "edges_in_train": int(base[g]), "edges_removed": int(got.get(g, 0)),
                                       "removed_frac": got.get(g, 0) / base[g]})
        pd.DataFrame(group_rows).to_csv(out.with_name("edge_removal_by_group.csv"), index=False)

    if extra:
        (out.with_name("edge_collab.json")).write_text(json.dumps(extra, indent=2))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(table.round(4).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
