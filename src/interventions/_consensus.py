"""LLaRD+GCN edits: clean and augment only where the LLM and a trained LightGCN agree.

Shared code of five interventions:

    consensus_drop    LLaRD+GCN head drop: remove head interactions both views doubt (direction remove)
    teacher_tail_add  LLaRD+GCN tail add: per user, add as many teacher-proposed tail
                      items as the drop would remove, nothing removed (direction add)
    consensus_swap    LLaRD+GCN head-to-tail swap: both halves (direction both)
    gcn_drop          GCN-only control of consensus_drop: no LLM noise condition
    gcn_swap          GCN-only control of consensus_swap: no LLM noise condition, no LLM veto

Why two views. Removing head interactions with the LLM alone also removes real
signal and costs accuracy, and adding the top items of a trained recommender
(as LLMRec does) mostly adds popular items. The LLM flags interactions it
cannot explain from text, the recommender favours what is already popular, so
each view alone is wrong in a predictable way.

The rule, per training interaction or candidate:

    remove (u, i)  i is a head item, the LLM flagged it as noise (CoT Step 2,
                   edge_scores tier 0) AND the teacher ranks it in the lower
                   half of u's own training items (teacher_pct < 0.5).
                   Order: teacher_pct, then LLaRD cosine, lowest first; at most
                   the budget; every user keeps min_keep interactions.
    add (u, j)     for each user with r_u removals, the user's r_u best tail
                   items by teacher score (not in train, valid or test), except
                   those the LLM vetoes: an item with an LLM profile whose
                   preference cosine to the user is below the median over the
                   user's own training items. Items without a profile get no
                   veto (their cosine is uninformative).

The gcn_* controls drop the LLM conditions (the noise tier and the veto) and
keep everything else, so the gap to consensus_* is the LLM's contribution. Run
them with the removal count of the matching consensus run (--budget).

So the user keeps the number of interactions (swap), the history length of a
sequential model is unchanged (an added row takes the timestamp and rating of
a removed one), head items lose only interactions both views doubt, and the
data gained goes to tail items both views find plausible for that user.

Teacher: the unchanged-data LightGCN baseline of the same seed (early-stopped
on valid; test never seen), precomputed by llard/teacher_scores.py into
data/<ds>/llard/teacher_s<seed>/. Nothing here is tuned on test or on valid.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from contract import ID_DTYPE, ITEM, TIME, USER, add_standard_args, load_inputs, write_outputs  # noqa: E402
from llard_head_drop import head_items, remove_in_order  # noqa: E402

DIRECTION = {"consensus_swap": "both", "consensus_drop": "remove", "teacher_tail_add": "add",
             "gcn_swap": "both", "gcn_drop": "remove"}
# gcn_*: the collaborative view alone (control for the LLM's share): no LLaRD noise tier in the
# removal rule and no LLM veto on the added tail items.
USE_LLM = {"consensus_swap": True, "consensus_drop": True, "teacher_tail_add": True, "gcn_swap": False, "gcn_drop": False}
TEACHER_PCT_MAX = 0.5


def consensus_removals(train, scores, teacher, stats, budget, rng, min_keep, use_llm=True):
    """Rows of ``train`` (with _row) to remove, in removal order."""
    frame = train.reset_index(drop=True).copy()
    frame["_row"] = np.arange(len(frame))
    frame = frame.merge(scores, on=[USER, ITEM], how="left").merge(teacher, on=[USER, ITEM], how="left")
    frame["tier"] = frame["tier"].fillna(3).astype(int)
    frame["cos"] = frame["cos"].fillna(np.inf)
    frame["teacher_pct"] = frame["teacher_pct"].fillna(1.0)
    frame["_jitter"] = rng.random(len(frame))
    frame = frame.sort_values(["teacher_pct", "cos", "_jitter"], kind="mergesort")
    is_noise = (frame["tier"] == 0) if use_llm else np.ones(len(frame), dtype=bool)
    cand = frame[frame[ITEM].isin(head_items(stats)) & is_noise & (frame["teacher_pct"] < TEACHER_PCT_MAX)]
    removed = remove_in_order(frame, cand, budget, min_keep)
    info = {
        "consensus_candidates": int(len(cand)),
        "llm_noise_head": int((frame[ITEM].isin(head_items(stats)) & (frame["tier"] == 0)).sum()),
    }
    return removed, info


def consensus_additions(removed, cands, use_veto=True):
    """One added row per removed row where an accepted tail candidate exists.

    The i-th removal of a user (by timestamp) is paired with the user's i-th
    accepted candidate (by teacher rank), so the added row inherits that
    removal's timestamp and rating.
    """
    vetoed = cands["item_has_profile"].astype(bool) & (cands["cos"] < cands["user_cos_median"])
    ok = cands[~vetoed] if use_veto else cands
    ok = ok.sort_values([USER, "rank"]).copy()
    ok["_k"] = ok.groupby(USER).cumcount()
    slots = removed.sort_values([USER, TIME]).copy()
    slots["_k"] = slots.groupby(USER).cumcount()
    added = slots[[USER, "_k", "rating", TIME]].merge(ok[[USER, "_k", ITEM, "rank"]], on=[USER, "_k"], how="inner")
    return added


def run(method: str, doc: str) -> None:
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_standard_args(parser)
    parser.add_argument("--min_keep", type=int, default=1)
    parser.add_argument("--teacher_dir", default=None, help="default <data>/llard/teacher_s<seed>")
    args = parser.parse_args()

    train, stats, budget = load_inputs(args)
    rng = np.random.default_rng(args.seed)
    data = Path(args.data)
    tdir = Path(args.teacher_dir) if args.teacher_dir else data / "llard" / f"teacher_s{args.seed}"
    if not (tdir / "edge_pct.csv").exists():
        raise SystemExit(f"{tdir} missing: run llard/teacher_scores.py --dataset {data.name} --seed {args.seed}")
    scores = pd.read_csv(data / "llard" / "edge_scores.csv", dtype=ID_DTYPE, usecols=[USER, ITEM, "tier", "cos"])
    teacher = pd.read_csv(tdir / "edge_pct.csv", dtype=ID_DTYPE)
    cands = pd.read_csv(tdir / "tail_cands.csv", dtype=ID_DTYPE)

    removed, info = consensus_removals(train, scores, teacher, stats, budget, rng, args.min_keep, USE_LLM[method])
    added = consensus_additions(removed, cands, use_veto=USE_LLM[method])

    keep = np.ones(len(train), dtype=bool)
    if method in ("consensus_swap", "consensus_drop", "gcn_swap", "gcn_drop"):
        keep[removed["_row"].to_numpy()] = False
    parts = [train.iloc[keep]]
    if method in ("consensus_swap", "teacher_tail_add", "gcn_swap"):
        parts.append(added[[USER, ITEM, "rating", TIME]])
    edited = pd.concat(parts, ignore_index=True).sort_values([USER, TIME], kind="mergesort").reset_index(drop=True)

    tail = set(stats.loc[stats["group"] == "tail", ITEM])
    info.update({
        "consensus_removed": int(len(removed)) if method != "teacher_tail_add" else 0,
        "consensus_added": int(len(added)) if method not in ("consensus_drop", "gcn_drop") else 0,
        "use_llm_in_removal": USE_LLM[method],
        "removal_set_size": int(len(removed)),
        "addition_set_size": int(len(added)),
        "added_mean_teacher_rank": float(added["rank"].mean()) if len(added) else None,
        "added_all_tail": bool(added[ITEM].isin(tail).all()),
        "teacher_dir": str(tdir.resolve()),
        "teacher_pct_max": TEACHER_PCT_MAX,
        "min_keep": args.min_keep,
        "llm_veto": bool(USE_LLM[method] and cands["item_has_profile"].any()),
        "rule": ("remove: head & LLM noise & teacher_pct<0.5, by teacher_pct then cos; " if USE_LLM[method] else
                 "remove: head & teacher_pct<0.5 (no LLM condition), by teacher_pct then cos; ")
                + ("add: per user as many as removed, teacher-top tail items not vetoed by LLaRD cosine"
                   if USE_LLM[method] else "add: per user as many as removed, teacher-top tail items (no veto)"),
        "teacher_checkpoint": json.loads((tdir / "stats.json").read_text())["checkpoint"],
    })
    write_outputs(args, train=train, edited=edited, method=method, direction=DIRECTION[method], extra=info)
