"""Compare A's prepared Pure data against session L's independent reference.json.

reference.json was computed straight from the raw CSVs by reference_checks.py
(no import of A's code). This script reads the files A's pipeline wrote
(runs/kuairand_pure/pure-v1/data, .../edits), maps ids back to the original
user/video ids and checks the same quantities one by one. Every check prints
PASS or FAIL; the JSON written to --out is the evidence file.

    python experiments/kuairand_pure/verification/session_L/compare_with_A.py \
        --reference runs/kuairand_pure/verification_L/reference.json \
        --out experiments/kuairand_pure/verification/session_L/data_comparison.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "experiments/kuairand_pure"))
sys.path.insert(0, str(HERE))
from common import DATA, RUNTIME, read  # noqa: E402  (A's path constants only)
from models import histories  # noqa: E402  (A's SASRec history builder, the thing under test)
from reference_checks import sha256_lines  # noqa: E402  (session L helper)

checks: list[dict] = []


def check(name, mine, theirs, note=""):
    ok = mine == theirs
    checks.append({"check": name, "reference_L": mine, "pipeline_A": theirs, "pass": bool(ok), "note": note})
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  L={mine}  A={theirs}"))


def a_event_to_zero_based(ids: pd.Series) -> list[str]:
    """A: 'file:000000123' (1-based).  L: 'file:122' (0-based)."""
    out = []
    for e in ids:
        name, n = e.rsplit(":", 1)
        out.append(f"{name}:{int(n) - 1}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ref = json.loads(args.reference.read_text())

    users = read(DATA / "train_only/users.csv")
    items = read(DATA / "train_only/items.csv")
    u_back = dict(zip(users.user_id, users.original_user_id))
    i_back = dict(zip(items.item_id, items.original_item_id))
    tp = ref["train_positives"]

    # --- eligible users / vocabulary -----------------------------------------------------------
    check("eligible users", tp["eligible_users"], len(users))
    check("vocabulary items", tp["vocabulary_items"], len(items))
    check("eligible user id hash", tp["eligible_user_hash"], sha256_lines(np.sort(users.original_user_id.values)))
    check("vocabulary id hash", tp["vocabulary_hash"], sha256_lines(np.sort(items.original_item_id.values)))
    check("mapping is dense 1..n and order-preserving",
          True, bool((users.user_id.values == np.arange(1, len(users) + 1)).all()
                     and (items.item_id.values == np.arange(1, len(items) + 1)).all()
                     and (np.diff(users.original_user_id.values) > 0).all()
                     and (np.diff(items.original_item_id.values) > 0).all()))

    train = read(DATA / "train_only/train.csv")
    check("train positive events (N)", tp["events_eligible_users"], len(train))
    check("train unique positive pairs", tp["unique_pairs_eligible_users"], len(train[["user_id", "item_id"]].drop_duplicates()))
    check("all train events are is_click=1", True, bool((train.label == 1).all()))
    check("budget floor(0.05*N)", tp["budget_if_N_is_eligible_events"], int(np.floor(0.05 * len(train))))

    # --- warm evaluation sets ------------------------------------------------------------------
    for src, key in [("standard_valid", "valid"), ("standard_test", "standard_test"), ("random_test", "random_test")]:
        d = read(DATA / f"{src}.csv")
        w = ref["warm_eval"][key]
        check(f"{src}: warm rows", w["rows"], len(d))
        check(f"{src}: clicks / non-clicks", [w["clicks"], w["non_clicks"]], [int(d.label.sum()), int((d.label == 0).sum())])
        check(f"{src}: users / items", [w["users"], w["items"]], [int(d.user_id.nunique()), int(d.item_id.nunique())])
        check(f"{src}: unique user-item pairs", w["unique_user_item_pairs"], len(d[["user_id", "item_id"]].drop_duplicates()))
        check(f"{src}: warm event-set hash", w["event_hash"],
              sha256_lines(sorted(a_event_to_zero_based(d.event_id))),
              "same events (file:row, 0-based) after mapping A's 1-based ids")
        g = d.groupby("user_id").label.agg(["min", "max", "size"])
        both = g[(g["min"] == 0) & (g["max"] == 1)]
        check(f"{src}: GAUC support users/events", [w["gauc_support_users"], w["gauc_support_events"]],
              [int(len(both)), int(both["size"].sum())])
        check(f"{src}: users with a positive (ranking support)", w["ranking_users_with_positive"],
              int(d[d.label == 1].user_id.nunique()))
        raw = ref["splits_raw"][key]["rows"]
        check(f"{src}: excluded rows + warm rows = raw rows", raw, len(d) + w["excluded_rows"])
        orig_users = d.user_id.map(u_back)
        orig_items = d.item_id.map(i_back)
        check(f"{src}: warm users/items are eligible users/vocabulary", True,
              bool(orig_users.isin(set(users.original_user_id)).all() and orig_items.isin(set(items.original_item_id)).all()))

    # --- forbidden pairs (train-only) ----------------------------------------------------------
    fb = read(DATA / "train_only/forbidden_pairs.csv")
    neg = set(zip(fb.user_id.map(u_back), fb.item_id.map(i_back)))
    pos = set(zip(train.user_id.map(u_back), train.item_id.map(i_back)))
    f = ref["forbidden_pairs_train_only"]
    check("negative pairs (eligible x vocabulary)", f["train_negative_pairs_eligible_vocab"], len(neg))
    check("train pairs with both labels", f["train_pairs_with_both_labels"], len(neg & pos))
    check("forbidden union hash (negatives + positive pairs)", f["forbidden_hash"],
          sha256_lines(sorted(f"{u},{i}" for u, i in (neg | pos))))

    # --- SASRec fixed train history ------------------------------------------------------------
    arr, lengths = histories(train, len(users), 50)
    lines = []
    for u in range(1, len(users) + 1):
        seq = arr[u, : lengths[u]]
        lines.append(f"{u_back[u]}:" + " ".join(str(i_back[int(i)]) for i in seq))
    h = ref["sasrec_history"]
    check("SASRec baseline history hash (last 50, time then row order)", h["history_hash"], sha256_lines(lines))
    check("SASRec users truncated at 50", h["users_truncated_at_50"],
          int((train.groupby("user_id").size() > 50).sum()))
    check("SASRec history lengths: min / max / empty", [2, 50, 0], [int(lengths[1:].min()), int(lengths[1:].max()), int((lengths[1:] == 0).sum())])

    # --- popularity ----------------------------------------------------------------------------
    pop = read(DATA / "train_only/popularity.csv")
    freq = train.groupby("item_id").size()
    check("popularity = pre-edit positive event frequency", True,
          bool((pop.set_index("item_id").popularity == freq.reindex(pop.item_id).values).all()))
    check("popularity order: freq desc, item_id asc", True,
          bool((pop.sort_values(["popularity", "item_id"], ascending=[False, True]).item_id.values == pop.item_id.values).all()))
    head_a = int(pop["head"].sum())
    p = ref["popularity"]
    checks.append({"check": "head size rule", "reference_L": {"floor": p["head_size_floor_20pct"], "ceil": p["head_size_ceil_20pct"]},
                   "pipeline_A": head_a, "pass": head_a in (p["head_size_floor_20pct"], p["head_size_ceil_20pct"]),
                   "note": "PROTOCOL says top 20% without a rounding rule; A uses round(0.2*n)=ceil here. "
                           "Documented ambiguity, not a defect; A should state the rule in the lock."})
    print(("PASS " if checks[-1]["pass"] else "FAIL ") + f"head size {head_a} within floor/ceil of 20%")

    # --- edits ---------------------------------------------------------------------------------
    em = json.loads((RUNTIME / "edits/manifest.json").read_text())
    base_ids = set(train.event_id)
    budget = tp["budget_if_N_is_eligible_events"]
    for m in ["baseline", "random_drop", "uniform_prune", "repeat_add", "random_add", "coserec"]:
        d = read(RUNTIME / "edits" / m / "train_edited.csv")
        added = d[~d.event_id.isin(base_ids)]
        removed = len(base_ids - set(d.event_id))
        want = 0 if m == "baseline" else budget
        check(f"edit {m}: edits actually made", want, removed + len(added))
        check(f"edit {m}: manifest budget matches", want, em[m]["budget"])
        check(f"edit {m}: only is_click=1 events", True, bool((d.label == 1).all()))
        if m in ("random_drop", "uniform_prune"):
            check(f"edit {m}: removed only, none added", [want, 0], [removed, len(added)])
        if m in ("repeat_add", "random_add", "coserec"):
            check(f"edit {m}: added only, none removed", [0, want], [removed, len(added)])
        if m in ("random_add", "coserec"):
            a_pairs = set(zip(added.user_id.map(u_back), added.item_id.map(i_back)))
            check(f"edit {m}: synthetic pairs avoid train negatives and positives", 0, len(a_pairs & (neg | pos)))
            check(f"edit {m}: synthetic pairs are unique", len(added), len(a_pairs))
        if m == "repeat_add":
            existing = set(zip(train.user_id, train.item_id))
            check("edit repeat_add: every copy is an existing train pair", 0,
                  int((~pd.Series(list(zip(added.user_id, added.item_id))).isin(existing)).sum()))
    rd, up = (read(RUNTIME / "edits" / m / "train_edited.csv") for m in ("random_drop", "uniform_prune"))
    check("random_drop and uniform_prune are different samples", False, set(rd.event_id) == set(up.event_id))

    out = {"protocol": "pure-v1", "reviewer": "session L", "passed": all(c["pass"] for c in checks),
           "n_checks": len(checks), "n_failed": sum(not c["pass"] for c in checks), "checks": checks}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str) + "\n")
    print(f"\n{out['n_checks'] - out['n_failed']}/{out['n_checks']} checks pass -> {args.out}")
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
