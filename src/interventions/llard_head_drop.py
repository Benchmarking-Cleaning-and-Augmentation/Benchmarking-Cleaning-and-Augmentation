"""LLaRD-based head drop: remove the head-item interactions an LLM judges to be noise.

Inspired by LLaRD (Wang et al., WWW 2025), but used as data cleaning: the LLM's
judgement decides which training interactions to drop, and only interactions
with a popular (head) item can be dropped. Tail interactions are never
removed, so the cleaning cannot make the data more head-heavy than it is.

The LLM side runs once per dataset in ``llard/`` (see llard/README.md) and
leaves ``data/<dataset>/llard/edge_scores.csv``, one row per training
interaction with

    tier   0 noise  : flagged in CoT Step 2 (noise identification among Low items)
           1 Low    : rated Low in Step 1, not flagged
           2 Medium : rated Medium
           3 unrated: older than the Step 1 window, never rated
           4 High   : rated High
    cos    cosine between the user's and the item's preference-knowledge
           embedding (Qwen3-Embedding of profile + keywords)

This script only reads that file, so it is cheap and deterministic. Among the
interactions with a head item (the team's fixed split in item_stats.csv) it
removes exactly ``budget`` in order of (tier, cos), lowest first: the
LLM-flagged noise goes first, then the Low items, and within a tier the
interactions least similar to the user's inferred preferences. A user always
keeps at least ``--min_keep`` interactions, because a user with no training
history breaks the sequential backbone.

The control with the same candidates and budget is head_random_drop.py.

    python src/interventions/llard_head_drop.py \
        --data data/ml1m --out runs/llard_head_drop_test --budget_frac 0.05 --seed 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from contract import (  # noqa: E402
    ID_DTYPE,
    ITEM,
    USER,
    add_standard_args,
    load_inputs,
    write_outputs,
)

TIER_NAMES = {0: "noise", 1: "low", 2: "medium", 3: "unrated", 4: "high"}


def head_items(stats: pd.DataFrame) -> set:
    """The team's fixed head items (top 20 % by training count) from item_stats.csv."""
    return set(stats.loc[stats["group"] == "head", ITEM])


def remove_in_order(frame: pd.DataFrame, candidates: pd.DataFrame, budget: int, min_keep: int) -> pd.DataFrame:
    """The first ``budget`` candidates that leave every user min_keep interactions.

    ``candidates`` is a subset of ``frame`` already in removal order. A user's
    size counts all of their interactions, so the tail interactions a user keeps
    count towards min_keep. Because the candidates are in global removal order,
    the within-user rank below is the order that user's rows would be removed in.
    """
    size = frame.groupby(USER)[ITEM].transform("size").loc[candidates.index]
    order_in_user = candidates.groupby(USER).cumcount()
    eligible = candidates[order_in_user < size - min_keep]
    return eligible.iloc[: min(budget, len(eligible))]


def apply(
    train: pd.DataFrame,
    scores: pd.DataFrame,
    stats: pd.DataFrame,
    budget: int,
    rng: np.random.Generator,
    min_keep: int = 1,
) -> tuple[pd.DataFrame, dict]:
    """Return the edited training split and what was removed, by tier."""
    if budget <= 0:
        return train.copy(), {}

    frame = train.reset_index(drop=True).copy()
    frame["_row"] = np.arange(len(frame))
    frame = frame.merge(scores[[USER, ITEM, "tier", "cos"]], on=[USER, ITEM], how="left")
    # An interaction with no score was never seen by the LLM: treat it as
    # unrated and as the least suspicious within that tier.
    frame["tier"] = frame["tier"].fillna(3).astype(int)
    frame["cos"] = frame["cos"].fillna(np.inf)
    # Random tie-break, drawn over all rows so the order does not depend on the head set.
    frame["_jitter"] = rng.random(len(frame))
    frame = frame.sort_values(["tier", "cos", "_jitter"], kind="mergesort")

    candidates = frame[frame[ITEM].isin(head_items(stats))]
    removed = remove_in_order(frame, candidates, budget, min_keep)

    keep = np.ones(len(train), dtype=bool)
    keep[removed["_row"].to_numpy()] = False
    edited = train.iloc[keep].reset_index(drop=True)

    by_tier = removed["tier"].map(TIER_NAMES).value_counts().to_dict()
    info = {f"llard_removed_{name}": int(by_tier.get(name, 0)) for name in TIER_NAMES.values()}
    info["llard_flagged_noise_total"] = int((frame["tier"] == 0).sum())
    info["llard_noise_share_of_removed"] = info["llard_removed_noise"] / max(len(removed), 1)
    info["llard_candidates"] = int(len(candidates))
    info["llard_candidate_noise"] = int((candidates["tier"] == 0).sum())
    return edited, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_standard_args(parser)
    parser.add_argument(
        "--knowledge", default=None,
        help="edge_scores.csv from llard/gen_relation.py (default <data>/llard/edge_scores.csv)",
    )
    parser.add_argument("--min_keep", type=int, default=1, help="interactions every user keeps")
    args = parser.parse_args()

    train, stats, budget = load_inputs(args)
    rng = np.random.default_rng(args.seed)

    knowledge = Path(args.knowledge) if args.knowledge else Path(args.data) / "llard" / "edge_scores.csv"
    if not knowledge.exists():
        raise SystemExit(
            f"{knowledge} not found. Generate the LLaRD knowledge first (llard/README.md):\n"
            f"  sbatch llard/scripts/knowledge.sbatch {Path(args.data).name}"
        )
    scores = pd.read_csv(knowledge, dtype=ID_DTYPE, usecols=[USER, ITEM, "tier", "cos"])

    edited, info = apply(train, scores, stats, budget, rng, min_keep=args.min_keep)

    # What generated the knowledge, so a later change of model is visible in the table.
    gen = {}
    for name in ("embed.json", "relation.json"):
        path = knowledge.parent / "stats" / name
        if path.exists():
            gen[name] = json.loads(path.read_text())
    extra = {
        "llm_model": "Qwen/Qwen3.6-35B-A3B-FP8",
        "embed_model": gen.get("embed.json", {}).get("model", "Qwen/Qwen3-Embedding-8B"),
        "knowledge_path": str(knowledge.resolve()),
        "min_keep": args.min_keep,
        "removal_order": "head items only; tier(noise<low<medium<unrated<high), then cos ascending",
        **info,
    }

    write_outputs(
        args,
        train=train,
        edited=edited,
        method="llard_head_drop",
        direction="remove",
        extra=extra,
    )


if __name__ == "__main__":
    main()
