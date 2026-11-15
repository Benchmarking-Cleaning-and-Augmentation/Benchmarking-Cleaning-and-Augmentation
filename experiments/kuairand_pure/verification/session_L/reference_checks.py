"""Session L independent reference for KuaiRand-Pure pure-v1.

Recomputes, straight from the three raw log files and without importing any
of session A's common code, every number PROTOCOL.md section 7 asks L to
check: split counts and boundaries, label preservation, eligible users and
item vocabulary, warm evaluation denominators per source, the train-only
forbidden pair set, edit budget, the fixed SASRec train histories and the
popularity table. The output JSON is what A's prepared data is compared
against (compare_with_A.py).

Every rule below is the reading of PROTOCOL.md written down explicitly.
Where the protocol leaves a choice open, the script records both readings
and the JSON marks it under "ambiguities" instead of silently picking one.

    python experiments/kuairand_pure/verification/session_L/reference_checks.py \
        --raw data/raw/kuairand/KuaiRand-Pure/data \
        --out runs/kuairand_pure/verification_L/reference.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Asia/Shanghai"
FILES = {
    "standard_early": "log_standard_4_08_to_4_21_pure.csv",
    "standard_late": "log_standard_4_22_to_5_08_pure.csv",
    "random": "log_random_4_22_to_5_08_pure.csv",
}
SPLITS = {
    # name: (file key, first date, last date), both ends inclusive, on the raw `date` field
    "train": ("standard_early", 20220408, 20220417),
    "valid": ("standard_early", 20220418, 20220421),
    "standard_test": ("standard_late", 20220422, 20220508),
    "random_test": ("random", 20220422, 20220508),
}
MAX_HISTORY = 50
BUDGET_FRAC = 0.05
EXPECTED_HEADER = [
    "user_id", "video_id", "date", "hourmin", "time_ms", "is_click", "is_like",
    "is_follow", "is_comment", "is_forward", "is_hate", "long_view", "play_time_ms",
    "duration_ms", "profile_stay_time", "comment_stay_time", "is_profile_enter",
    "is_rand", "tab",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_lines(lines) -> str:
    h = hashlib.sha256()
    for line in lines:
        h.update(str(line).encode())
        h.update(b"\n")
    return h.hexdigest()


def event_hash(df: pd.DataFrame) -> str:
    """Hash of the event set as sorted 'file:row' strings (row = 0-based data row, header excluded)."""
    return sha256_lines(sorted(df["event_id"]))


def load(raw: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for key, name in FILES.items():
        path = raw / name
        header = path.open().readline().strip().split(",")
        assert header == EXPECTED_HEADER, (name, header)
        df = pd.read_csv(path)
        df["src_file"] = name
        df["src_row"] = np.arange(len(df), dtype=np.int64)
        df["event_id"] = name + ":" + df["src_row"].astype(str)
        out[key] = df
    return out


def time_checks(df: pd.DataFrame) -> dict:
    t = pd.to_datetime(df.time_ms, unit="ms", utc=True).dt.tz_convert(TZ)
    derived = t.dt.strftime("%Y%m%d").astype(int)
    label = pd.to_datetime(
        df.date.astype(str) + df.hourmin.astype(str).str.zfill(4), format="%Y%m%d%H%M"
    ).dt.tz_localize(TZ)
    delta_h = (t - label).dt.total_seconds() / 3600
    mism = df[derived != df.date]
    return {
        "date_matches_time_ms_in_asia_shanghai": float((derived == df.date).mean()),
        "date_mismatch_rows": int(len(mism)),
        "date_mismatch_hourmin_values": {int(k): int(v) for k, v in mism.hourmin.value_counts().items()},
        "time_ms_minus_date_hourmin_hours": {
            str(q): round(float(v), 3) for q, v in delta_h.quantile([0, 0.01, 0.5, 0.99, 1]).items()
        },
        "date_monotone_in_time_ms_order": bool((np.diff(df.sort_values("time_ms").date.values) >= 0).all()),
    }


def split_frame(raw: dict[str, pd.DataFrame], name: str) -> pd.DataFrame:
    key, lo, hi = SPLITS[name]
    df = raw[key]
    return df[(df.date >= lo) & (df.date <= hi)].copy()


def describe(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "users": int(df.user_id.nunique()),
        "items": int(df.video_id.nunique()),
        "clicks": int(df.is_click.sum()),
        "non_clicks": int((df.is_click == 0).sum()),
        "click_rate": round(float(df.is_click.mean()), 6) if len(df) else None,
        "dates": [int(df.date.min()), int(df.date.max())] if len(df) else None,
        "rows_per_date": {int(k): int(v) for k, v in df.date.value_counts().sort_index().items()},
        "tab": {
            int(k): {"rows": int(g.size), "clicks": int(g.sum())}
            for k, g in df.groupby("tab").is_click
        },
        "event_hash": event_hash(df),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ref: dict = {"protocol": "pure-v1", "checker": "session L reference_checks.py", "ambiguities": []}
    ref["raw_sha256"] = {name: sha256_file(args.raw / name) for name in FILES.values()}
    raw = load(args.raw)

    ref["raw"] = {}
    for key, df in raw.items():
        ref["raw"][FILES[key]] = {
            "rows": int(len(df)),
            "nulls": int(df.isna().sum().sum()),
            "is_rand": {int(k): int(v) for k, v in df.is_rand.value_counts().items()},
            "is_click_values": sorted(int(v) for v in df.is_click.unique()),
            "exact_duplicate_rows": int(df.drop(columns=["src_row", "event_id"]).duplicated().sum()),
            "duplicate_user_video_time_ms": int(df.duplicated(["user_id", "video_id", "time_ms"]).sum()),
            "time": time_checks(df),
        }

    # ---- splits on the raw date field --------------------------------------------------------
    S = {name: split_frame(raw, name) for name in SPLITS}
    early = raw["standard_early"]
    covered = len(S["train"]) + len(S["valid"])
    ref["split_coverage"] = {
        "standard_early_rows": int(len(early)),
        "train_plus_valid_rows": int(covered),
        "standard_early_rows_outside_train_valid": int(len(early) - covered),
        "standard_late_rows_outside_test_dates": int(len(raw["standard_late"]) - len(S["standard_test"])),
        "random_rows_outside_test_dates": int(len(raw["random"]) - len(S["random_test"])),
    }
    ids = {k: set(v.event_id) for k, v in S.items()}
    ref["split_overlap_event_ids"] = {
        f"{a}&{b}": len(ids[a] & ids[b]) for i, a in enumerate(ids) for b in list(ids)[i + 1:]
    }
    ref["splits_raw"] = {k: describe(v) for k, v in S.items()}

    # time boundary: global and per user
    tr, va = S["train"], S["valid"]
    first_valid = va.groupby("user_id").time_ms.min()
    j = tr.join(first_valid.rename("fv"), on="user_id")
    ref["time_boundary"] = {
        "max_train_time_ms": int(tr.time_ms.max()),
        "min_valid_time_ms": int(va.time_ms.min()),
        "train_events_at_or_after_global_min_valid_time": int((tr.time_ms >= va.time_ms.min()).sum()),
        "train_clicks_at_or_after_global_min_valid_time": int(((tr.time_ms >= va.time_ms.min()) & (tr.is_click == 1)).sum()),
        "train_events_at_or_after_same_users_first_valid_event": int((j.time_ms >= j.fv).sum()),
        "max_valid_time_ms": int(va.time_ms.max()),
        "min_standard_test_time_ms": int(S["standard_test"].time_ms.min()),
        "min_random_test_time_ms": int(S["random_test"].time_ms.min()),
        "note": "date/hourmin are an hour-rounded label; events in the 23h hour can carry the next date. "
                "Splits follow the raw date field as PROTOCOL.md section 2 requires.",
    }

    # ---- training positives, eligible users, vocabulary ---------------------------------------
    pos = tr[tr.is_click == 1]
    per_user = pos.groupby("user_id").size()
    eligible = np.sort(per_user[per_user >= 2].index.values)
    elig_pos = pos[pos.user_id.isin(eligible)]
    vocab = np.sort(elig_pos.video_id.unique())
    n_all = int(len(pos))
    n_elig = int(len(elig_pos))
    ref["train_positives"] = {
        "events_all_users": n_all,
        "unique_pairs_all_users": int(pos[["user_id", "video_id"]].drop_duplicates().shape[0]),
        "users_with_any_positive": int(per_user.size),
        "users_with_exactly_one_positive_excluded": int((per_user == 1).sum()),
        "train_users_with_no_positive": int(tr.user_id.nunique() - per_user.size),
        "eligible_users": int(eligible.size),
        "eligible_user_hash": sha256_lines(eligible),
        "events_eligible_users": n_elig,
        "unique_pairs_eligible_users": int(elig_pos[["user_id", "video_id"]].drop_duplicates().shape[0]),
        "repeated_positive_events_eligible": int(n_elig - elig_pos[["user_id", "video_id"]].drop_duplicates().shape[0]),
        "vocabulary_items": int(vocab.size),
        "vocabulary_hash": sha256_lines(vocab),
        "random_pool_items": int(raw["random"].video_id.nunique()),
        "random_pool_items_missing_from_vocabulary": int(len(set(raw["random"].video_id) - set(vocab))),
        "budget_if_N_is_eligible_events": math.floor(BUDGET_FRAC * n_elig),
        "budget_if_N_is_all_events": math.floor(BUDGET_FRAC * n_all),
    }
    ref["ambiguities"].append({
        "item": "edit budget N",
        "detail": "PROTOCOL 4 says N is the pre-edit training positive count 'fixed above'. Section 3 fixes eligible "
                  "users (>=2 positives) and the vocabulary from them, so N most naturally counts eligible users' "
                  "positives. Both values are recorded; A's lock must state which one is used.",
        "values": {"eligible": math.floor(BUDGET_FRAC * n_elig), "all": math.floor(BUDGET_FRAC * n_all)},
    })

    # ---- warm evaluation sets -----------------------------------------------------------------
    elig_set, vocab_set = set(eligible.tolist()), set(vocab.tolist())
    ref["warm_eval"] = {}
    for name in ("valid", "standard_test", "random_test"):
        df = S[name]
        warm = df[df.user_id.isin(elig_set) & df.video_id.isin(vocab_set)]
        users_both = warm.groupby("user_id").is_click.agg(["min", "max", "size"])
        both = users_both[(users_both["min"] == 0) & (users_both["max"] == 1)]
        d = describe(warm)
        d.update({
            "excluded_rows": int(len(df) - len(warm)),
            "excluded_rate": round(float(1 - len(warm) / len(df)), 6),
            "excluded_cold_user_rows": int((~df.user_id.isin(elig_set)).sum()),
            "excluded_cold_item_rows_only": int((df.user_id.isin(elig_set) & ~df.video_id.isin(vocab_set)).sum()),
            "gauc_support_users": int(both.shape[0]),
            "gauc_support_events": int(both["size"].sum()),
            "gauc_excluded_users_single_class": int(users_both.shape[0] - both.shape[0]),
            "ranking_users_with_positive": int(warm[warm.is_click == 1].user_id.nunique()),
            "unique_user_item_pairs": int(warm[["user_id", "video_id"]].drop_duplicates().shape[0]),
            "repeated_exposure_rows": int(len(warm) - warm[["user_id", "video_id"]].drop_duplicates().shape[0]),
        })
        ref["warm_eval"][name] = d
    a, b = set(S["standard_test"].user_id) & elig_set, set(S["random_test"].user_id) & elig_set
    ref["warm_eval"]["standard_random_user_intersection"] = len(a & b)

    # ---- train-only forbidden pairs for augmentation ------------------------------------------
    neg_pairs = set(map(tuple, tr[tr.is_click == 0][["user_id", "video_id"]].drop_duplicates().values))
    pos_pairs = set(map(tuple, pos[["user_id", "video_id"]].drop_duplicates().values))
    elig_neg = {p for p in neg_pairs if p[0] in elig_set and p[1] in vocab_set}
    elig_pos_pairs = {p for p in pos_pairs if p[0] in elig_set}
    ref["forbidden_pairs_train_only"] = {
        "train_negative_pairs_all": len(neg_pairs),
        "train_negative_pairs_eligible_vocab": len(elig_neg),
        "train_pairs_with_both_labels_all_users": len(neg_pairs & pos_pairs),
        "train_pairs_with_both_labels": len(elig_neg & elig_pos_pairs),
        "eligible_positive_pairs": len(elig_pos_pairs),
        "forbidden_union_eligible_vocab": len(elig_neg | elig_pos_pairs),
        "candidate_pairs_eligible_x_vocab": int(eligible.size) * int(vocab.size),
        "free_candidates_for_random_add": int(eligible.size) * int(vocab.size) - len(elig_neg | elig_pos_pairs),
        "forbidden_hash": sha256_lines(sorted(f"{u},{i}" for u, i in (elig_neg | elig_pos_pairs))),
    }

    # ---- SASRec fixed train histories ---------------------------------------------------------
    h = elig_pos.sort_values(["time_ms", "src_row"])
    hist = h.groupby("user_id").tail(MAX_HISTORY)
    lens = hist.groupby("user_id").size()
    last_t = h.groupby("user_id").time_ms.max()
    lines = (f"{u}:" + " ".join(map(str, g.video_id.tolist())) for u, g in hist.groupby("user_id", sort=True))
    ref["sasrec_history"] = {
        "order_key": "(time_ms, source row) ascending, last 50 kept",
        "users": int(lens.size),
        "length_quantiles": {str(q): float(v) for q, v in lens.quantile([0, 0.25, 0.5, 0.75, 1]).items()},
        "users_truncated_at_50": int((h.groupby("user_id").size() > MAX_HISTORY).sum()),
        "users_with_empty_history_in_baseline": 0,
        "history_hash": sha256_lines(lines),
        "items_in_history_outside_vocabulary": int((~hist.video_id.isin(vocab_set)).sum()),
    }
    for name in ("valid", "standard_test", "random_test"):
        df = S[name]
        warm = df[df.user_id.isin(elig_set) & df.video_id.isin(vocab_set)]
        first = warm.groupby("user_id").time_ms.min()
        jj = last_t.to_frame("last").join(first.rename("first"), how="inner")
        ref["sasrec_history"][f"users_whose_history_ends_after_first_{name}_event"] = int((jj["last"] >= jj["first"]).sum())

    # ---- popularity from pre-edit training positive event frequency ---------------------------
    freq = elig_pos.video_id.value_counts()
    tab = pd.DataFrame({"item": vocab})
    tab["freq"] = tab.item.map(freq).fillna(0).astype(int)
    tab = tab.sort_values(["freq", "item"], ascending=[False, True]).reset_index(drop=True)
    n_head_floor = int(math.floor(0.2 * len(tab)))
    n_head_ceil = int(math.ceil(0.2 * len(tab)))
    ref["popularity"] = {
        "basis": "eligible users' pre-edit training positive event counts over the vocabulary",
        "head_size_floor_20pct": n_head_floor,
        "head_size_ceil_20pct": n_head_ceil,
        "head_hash_floor": sha256_lines(sorted(tab.item[:n_head_floor].tolist())),
        "head_events_share_floor": round(float(tab.freq[:n_head_floor].sum() / tab.freq.sum()), 6),
        "freq_at_boundary": [int(tab.freq[n_head_floor - 1]), int(tab.freq[n_head_floor])],
        "ties_crossing_boundary": int((tab.freq == tab.freq[n_head_floor - 1]).sum()),
    }
    if n_head_floor != n_head_ceil:
        ref["ambiguities"].append({
            "item": "head size",
            "detail": "20% of the vocabulary is not an integer; floor and ceil both recorded.",
            "values": {"floor": n_head_floor, "ceil": n_head_ceil},
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ref, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
