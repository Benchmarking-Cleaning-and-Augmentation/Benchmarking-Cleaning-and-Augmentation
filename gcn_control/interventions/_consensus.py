"""Consensus edit: clean and augment only where the LLM and a trained recommender agree.

Shared code of three interventions:

    consensus_swap    remove the consensus-noise head interactions and, for each
                      user, add as many consensus-plausible tail items (direction both)
    consensus_drop    only the removal half (direction remove)
    teacher_tail_add  only the addition half, the same added rows (direction add)

Why two views. The earlier results showed two failure modes. Removing head
interactions (llard_head_drop, head_random_drop) lowers popularity bias but
costs 2 to 7 % Recall, partly because the removed interactions were real
signal and partly because users and head items simply lose data. Adding pairs
from a recommender's own top list (LLMRec) helps accuracy but the added items
are 93 to 99 % head, so bias grows. Each view alone is wrong in a predictable
way: the LLM flags interactions it cannot explain from text, the recommender
favours what is already popular.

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
# gcn_*: the collaborative view alone (control for the LLM's share in the consensus): same removal rule
# without the LLaRD tier condition, same teacher tail additions.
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


def consensus_additions(removed, cands, add_ratio=1.0, rng=None):
    """One added row per removed row where a non-vetoed tail candidate exists.

    budget_curve copy: with add_ratio != 1 a user with r_u removals gets round(r_u * add_ratio)
    slots; the slots cycle over the user's removed rows for timestamp and rating.

    The i-th removal of a user (by timestamp) is paired with the user's i-th
    accepted candidate (by teacher rank), so the added row inherits that
    removal's timestamp and rating.
    """
    ok = cands[~(cands["item_has_profile"] & (cands["cos"] < cands["user_cos_median"]))]
    ok = ok.sort_values([USER, "rank"]).copy()
    ok["_k"] = ok.groupby(USER).cumcount()
    slots = removed.sort_values([USER, TIME]).copy()
    if add_ratio < 1.0:
        # a global random subset of the removals gets a replacement (per-user rounding would
        # drop every user with a single removal, i.e. most Amazon users)
        n = int(round(len(slots) * add_ratio))
        keep = np.sort((rng if rng is not None else np.random.default_rng(0)).permutation(len(slots))[:n])
        slots = slots.iloc[keep].sort_values([USER, TIME]).copy()
    elif add_ratio > 1.0:
        parts = []
        for _, g in slots.groupby(USER, sort=False):
            n = int(round(len(g) * add_ratio))
            if n > 0:
                parts.append(g.iloc[np.arange(n) % len(g)])
        slots = pd.concat(parts, ignore_index=True) if parts else slots.iloc[0:0].copy()
    slots["_k"] = slots.groupby(USER).cumcount()
    added = slots[[USER, "_k", "rating", TIME]].merge(ok[[USER, "_k", ITEM, "rank"]], on=[USER, "_k"], how="inner")
    return added


def run(method: str, doc: str) -> None:
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_standard_args(parser)
    parser.add_argument("--min_keep", type=int, default=1)
    parser.add_argument("--add_ratio", type=float, default=1.0, help="added rows per removed row (budget_curve)")
    parser.add_argument("--teacher_dir", default=None, help="default data/llard/teacher_s<seed>")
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
    added = consensus_additions(removed, cands, args.add_ratio, rng)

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
        "add_ratio": args.add_ratio,
        "llm_veto": bool(cands["item_has_profile"].any()),
        "rule": ("remove: head & LLM noise & teacher_pct<0.5, by teacher_pct then cos; " if USE_LLM[method] else
                 "remove: head & teacher_pct<0.5 (no LLM condition), by teacher_pct then cos; ")
                + "add: per user as many as removed, teacher-top tail items not vetoed by LLaRD cosine",
        "teacher_checkpoint": json.loads((tdir / "stats.json").read_text())["checkpoint"],
    })
    write_outputs(args, train=train, edited=edited, method=method, direction=DIRECTION[method], extra=info)
