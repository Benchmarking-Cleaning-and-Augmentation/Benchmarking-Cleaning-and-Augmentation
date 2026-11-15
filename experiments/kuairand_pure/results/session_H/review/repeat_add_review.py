"""Session H pre-lock review of repeat_add x SASRec on KuaiRand-Pure (pure-v1).

Read-only analysis. It does not write a split, an evaluator or any training
input, and its numbers are provisional until session A publishes
protocol-lock.json. It only reads the training-period standard log, plus the
test logs for one leakage-free overlap count (test labels are not used).

What it measures:
  * the pure-v1 training set as PROTOCOL.md section 3 defines it (is_click=1,
    dates 20220408-20220417), eligible users (>= 2 positives), the vocabulary
    and the budget floor(0.05 * N);
  * natural repeats: duplicate (user, item) events and back-to-back repeats
    of the same item in each user's (time_ms, event_id) sequence;
  * a simulation of the existing repeat_add rule (uniform with replacement,
    same timestamp, synthetic event ids after the originals) with seed 1. It
    counts how many synthetic copies become an "x then x" next-item target
    for SASRec and how many fall in the last 50 positions that SASRec reads.

The simulation is only an estimate of the effect. The edit actually used is
the one session A's common adapter produces and the lock records.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path(sys.argv[1])
OUT = Path(sys.argv[2])
MAXLEN = 50

def load(name):
    df = pd.read_csv(RAW / name)
    df.insert(0, "event_id", [f"{name}:{i}" for i in range(len(df))])
    df["row"] = np.arange(len(df))
    return df

std = load("log_standard_4_08_to_4_21_pure.csv")
r = {}
r["standard_4_08_to_4_21_rows"] = len(std)
r["standard_4_08_to_4_21_date_range"] = [int(std.date.min()), int(std.date.max())]
r["standard_4_08_to_4_21_is_rand_values"] = sorted(map(int, std.is_rand.unique()))
r["standard_4_08_to_4_21_nulls"] = int(std[["user_id","video_id","date","time_ms","is_click","tab"]].isna().sum().sum())

# date versus time_ms: which UTC offset reproduces the date field exactly
for off in (0, 8):
    d = pd.to_datetime(std.time_ms, unit="ms", utc=True) + pd.Timedelta(hours=off)
    r[f"date_matches_time_ms_utc+{off}"] = float((d.dt.strftime("%Y%m%d").astype(int) == std.date).mean())

train = std[(std.date >= 20220408) & (std.date <= 20220417)]
valid = std[(std.date >= 20220418) & (std.date <= 20220421)]
r["train_period_exposures"] = len(train)
r["valid_period_exposures"] = len(valid)
r["train_period_click_rate"] = float(train.is_click.mean())
r["train_period_tab_click_rate"] = {int(k): [int(v["n"]), float(v["rate"])] for k, v in
    train.groupby("tab").is_click.agg(n="size", rate="mean").iterrows()}

pos = train[train.is_click == 1].sort_values(["user_id", "time_ms", "row"], kind="mergesort")
r["train_positive_events_all_users"] = len(pos)
cnt = pos.groupby("user_id").size()
elig = cnt[cnt >= 2].index
r["users_with_train_positive"] = int(cnt.size)
r["eligible_users_ge2_positives"] = int(len(elig))
r["excluded_users_lt2_positives"] = int((cnt < 2).sum())
pos = pos[pos.user_id.isin(elig)].reset_index(drop=True)
N = len(pos)
K = int(np.floor(0.05 * N))
r["N_train_positive_events_eligible"] = N
r["budget_floor_0.05N"] = K
r["vocabulary_items"] = int(pos.video_id.nunique())
r["unique_user_item_pairs"] = int(pos[["user_id","video_id"]].drop_duplicates().shape[0])
r["natural_duplicate_events"] = N - r["unique_user_item_pairs"]

def adjacency(df):
    """Back-to-back same-item positions in each user's (time_ms, order) sequence."""
    same_user = df.user_id.values[1:] == df.user_id.values[:-1]
    same_item = df.video_id.values[1:] == df.video_id.values[:-1]
    return int((same_user & same_item).sum())

r["natural_back_to_back_repeats"] = adjacency(pos)
r["natural_same_user_time_ms_ties"] = int(pos.duplicated(["user_id","time_ms"]).sum())

# Simulated repeat_add: uniform with replacement, same time_ms, synthetic ids after originals
rng = np.random.default_rng(1)
pick = rng.choice(N, size=K, replace=True)
extra = pos.iloc[pick].copy()
extra["row"] = 10**9 + np.arange(K)          # synthetic event ids sort after every original
extra["synthetic"] = True
base = pos.assign(synthetic=False)
edited = pd.concat([base, extra], ignore_index=True).sort_values(["user_id","time_ms","row"], kind="mergesort").reset_index(drop=True)
vc = pd.Series(pick).value_counts()
r["sim_distinct_events_copied"] = int(vc.size)
r["sim_events_copied_more_than_once"] = int((vc > 1).sum())
r["sim_max_copies_of_one_event"] = int(vc.max())
r["sim_edited_rows"] = len(edited)
r["sim_back_to_back_repeats_total"] = adjacency(edited)
r["sim_back_to_back_repeats_added"] = r["sim_back_to_back_repeats_total"] - r["natural_back_to_back_repeats"]
# A synthetic copy is an easy SASRec target if the item just before it is the same item
prev_item = edited.groupby("user_id").video_id.shift(1)
easy = edited.synthetic & (prev_item == edited.video_id)
r["sim_synthetic_targets_preceded_by_same_item"] = int(easy.sum())
r["sim_share_of_synthetic_that_are_easy_targets"] = float(easy.sum() / K)
# SASRec training targets: every position after the first in each user's sequence
targets_base = int(N - len(elig))
targets_edit = int(len(edited) - len(elig))
r["sasrec_train_targets_baseline"] = targets_base
r["sasrec_train_targets_edited"] = targets_edit
r["share_of_edited_targets_that_are_synthetic_easy_repeats"] = float(easy.sum() / targets_edit)
r["share_of_edited_targets_that_are_any_back_to_back_repeat"] = float(r["sim_back_to_back_repeats_total"] / targets_edit)
r["share_of_baseline_targets_that_are_natural_back_to_back_repeat"] = float(r["natural_back_to_back_repeats"] / targets_base)
# Evaluation input: last MAXLEN items at the train cutoff
tail = edited.groupby("user_id").tail(MAXLEN)
r["sim_synthetic_rows_inside_last50_history"] = int(tail.synthetic.sum())
last = edited.groupby("user_id").tail(2)
two = last.groupby("user_id").video_id.agg(lambda s: len(s) == 2 and s.iloc[0] == s.iloc[1])
r["sim_users_whose_history_ends_in_x_x"] = int(two.sum())
base_last = base.groupby("user_id").tail(2).groupby("user_id").video_id.agg(lambda s: len(s) == 2 and s.iloc[0] == s.iloc[1])
r["baseline_users_whose_history_ends_in_x_x"] = int(base_last.sum())
r["sim_users_touched"] = int(extra.user_id.nunique())
inside = base.groupby("user_id").tail(MAXLEN)
r["baseline_rows_inside_last50_history"] = len(inside)
r["sim_original_rows_pushed_out_of_last50"] = int(len(inside) - (len(tail) - int(tail.synthetic.sum())))

# Re-exposure in later logs: share of test events whose item is in the user's
# training positives. Uses only (user, item) membership, not test labels.
seen = set(zip(pos.user_id, pos.video_id))
for name in ("log_standard_4_22_to_5_08_pure.csv", "log_random_4_22_to_5_08_pure.csv"):
    t = pd.read_csv(RAW / name, usecols=["user_id","video_id"])
    t = t[t.user_id.isin(elig)]
    r[f"{name}:eligible_user_events"] = len(t)
    r[f"{name}:share_item_in_user_train_positives"] = float(np.mean([p in seen for p in zip(t.user_id, t.video_id)]))

OUT.write_text(json.dumps(r, indent=2) + "\n")
print(json.dumps(r, indent=2))
