"""Build the fixed substrate from a dataset that already ships its own splits.

``prepare_data.py`` takes one raw interaction file and splits it. Some
benchmarks hand you the splits instead, and then re-splitting them is the wrong
thing to do: the published numbers everyone else reports are on those exact
files, so making our own split would quietly put this study on a different
dataset from the literature it wants to be compared with.

This script is for that case. It keeps the given splits byte for byte and only
adds the parts the pipeline needs on top: the popularity counts, the head/tail
partition and the item universe. Everything downstream -- intervene.py,
run_backbone.py, evaluate.py -- then works exactly as it does for MovieLens,
because the output files are the same five files.

Built for the Amazon Reviews 2023 5-core "leave-last-out" benchmark
-------------------------------------------------------------------
Those files are gzipped CSVs with the header::

    user_id,parent_asin,rating,timestamp,history

and the split, for a user with N interactions in time order, is::

    train   the first N - 2
    valid   the (N - 1)th
    test    the Nth

So every user has exactly one test item. That is worth knowing when reading the
results: Recall@K is then a hit rate, and NDCG@K has an ideal DCG of 1. The
metrics code needs no change, but the numbers are not comparable in absolute
terms with MovieLens, where a user has roughly ten test items. Comparisons
inside one dataset, which is all this study makes, are unaffected.

Usage
-----
    python src/prepare_presplit.py \
        --train data/raw/amazon/Video_Games.train.csv.gz \
        --valid data/raw/amazon/Video_Games.valid.csv.gz \
        --test  data/raw/amazon/Video_Games.test.csv.gz \
        --out   data/amazon_video_games

The ``history`` column is dropped, because src/sequences.py rebuilds the same
histories from the train and valid files for a sequential backbone. It is used
first, though: ``--check_history`` (on by default) compares our reconstruction
against theirs and reports any disagreement, which is a free correctness check
on real data rather than on a fixture.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_data import (  # noqa: E402
    ITEM,
    RATING,
    TIME,
    USER,
    _ALIASES,
    apply_k_core,
    build_item_stats,
)

ID_DTYPE = {"user_id": str, "item_id": str}
HISTORY = "history"


def load_split(path: Path) -> tuple[pd.DataFrame, pd.Series | None]:
    """Read one pre-split file into our four columns, plus its history column.

    Ids are read as strings throughout. An Amazon parent_asin such as
    0205616461 read as a number loses its leading zero and merges with a
    different product.
    """
    frame = pd.read_csv(path, dtype=str)
    frame = frame.rename(
        columns={c: _ALIASES.get(str(c).lower(), c) for c in frame.columns}
    )

    missing = [c for c in (USER, ITEM, TIME) if c not in frame.columns]
    if missing:
        raise SystemExit(
            f"{path} is missing column(s) {missing} after parsing. "
            f"Columns found: {list(frame.columns)}. The Amazon Reviews 2023 "
            f"rating files are headed user_id,parent_asin,rating,timestamp"
            f"[,history]."
        )

    history = frame[HISTORY] if HISTORY in frame.columns else None

    if RATING not in frame.columns:
        frame[RATING] = "1.0"
    for numeric in (RATING, TIME):
        frame[numeric] = pd.to_numeric(frame[numeric], errors="coerce")

    return frame[[USER, ITEM, RATING, TIME]], history


def check_history(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    their_history: pd.Series,
    test_users: pd.Series,
    sample: int = 2000,
) -> list[str]:
    """Compare our rebuilt test histories against the ones shipped in the file.

    The benchmark's ``history`` column for a test row is that user's
    interactions before the test timestamp, which is exactly what
    ``sequences.py`` assembles from train plus valid for a sequential backbone.
    Two independent constructions of the same thing is the strongest check
    available here, and it runs on the real data rather than a fixture.

    Only the overlap is compared. Their history is untruncated while ours is cut
    to the most recent ``max_len``, so the comparison is made on the tail of
    theirs, and a disagreement there is a real disagreement about order or
    membership.
    """
    from sequences import ordered_histories

    problems = []
    h_train = ordered_histories(train)
    h_valid = ordered_histories(valid)

    theirs = {
        str(user): str(hist).split()
        for user, hist in zip(test_users, their_history)
        if isinstance(hist, str) and hist.strip()
    }
    if not theirs:
        return ["the history column was empty, so nothing could be cross-checked"]

    users = list(theirs)[:sample]
    mismatched = 0
    checked = 0
    for user in users:
        ours = h_train.get(user, []) + h_valid.get(user, [])
        if not ours:
            continue
        checked += 1
        overlap = min(len(ours), len(theirs[user]))
        if ours[-overlap:] != theirs[user][-overlap:]:
            mismatched += 1

    if checked == 0:
        return ["no user had both a shipped history and a reconstructed one"]
    if mismatched:
        problems.append(
            f"{mismatched} of {checked} sampled users' reconstructed histories "
            f"disagree with the history column shipped in the file. Our "
            f"sequence builder and the benchmark's own splitting do not agree, "
            f"so a sequential backbone would train on something other than the "
            f"published task."
        )
    else:
        print(
            f"  history cross-check: {checked} users, all reconstructed "
            f"histories match the shipped history column"
        )
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="the given training split")
    parser.add_argument("--valid", required=True, help="the given validation split")
    parser.add_argument("--test", required=True, help="the given test split")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--partition", choices=["two", "three"], default="two")
    parser.add_argument(
        "--k_core",
        type=int,
        default=0,
        help="0 (the default) keeps the given splits untouched. Any other value "
        "would drop interactions and change the published task, so it is only "
        "there for a deliberate experiment.",
    )
    parser.add_argument(
        "--check_history",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="cross-check our rebuilt histories against the file's history column",
    )
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train, _ = load_split(Path(args.train))
    valid, _ = load_split(Path(args.valid))
    test, test_history = load_split(Path(args.test))

    print(
        f"given splits: train {len(train):,}  valid {len(valid):,}  "
        f"test {len(test):,}"
    )

    if args.check_history and test_history is not None:
        # test[USER] and test_history came out of the same read in the same
        # row order, so they line up positionally.
        problems = check_history(train, valid, test, test_history, test[USER])
        if problems:
            raise SystemExit("history cross-check failed:\n  " + "\n  ".join(problems))

    # The splits are kept as given. k-core is available but off, because these
    # files are already 5-core and filtering again would mean reporting numbers
    # on a dataset nobody else has.
    if args.k_core > 1:
        print(
            f"\nWARNING: re-applying {args.k_core}-core to splits that were "
            f"already filtered. The result is no longer the published benchmark."
        )
        combined = pd.concat([train, valid, test], ignore_index=True)
        kept = set(map(tuple, apply_k_core(combined, args.k_core)[[USER, ITEM]].to_numpy()))

        def keep(frame):
            mask = [
                (user, item) in kept
                for user, item in zip(frame[USER], frame[ITEM])
            ]
            return frame[mask].reset_index(drop=True)

        train, valid, test = keep(train), keep(valid), keep(test)

    # Same convention as prepare_data.py: the Coverage denominator is every item
    # observed anywhere in the dataset, including items that only appear in
    # test, so that an item no condition ever recommends still counts against
    # coverage.
    universe = sorted(
        pd.concat([train[ITEM], valid[ITEM], test[ITEM]]).unique().tolist()
    )

    # Popularity is counted on the training split only, before any intervention.
    # This is the invariant the whole study rests on.
    stats = build_item_stats(train, universe, args.partition)

    train.to_csv(out / "train.csv", index=False)
    valid.to_csv(out / "valid.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    stats.to_csv(out / "item_stats.csv", index=False)

    tail_items = set(stats.loc[stats["group"] == "tail", ITEM])
    test_tail = test[test[ITEM].isin(tail_items)]
    n_users = int(pd.concat([train[USER], valid[USER], test[USER]]).nunique())
    test_per_user = len(test) / max(1, test[USER].nunique())

    meta = {
        "source_train": str(Path(args.train).resolve()),
        "source_valid": str(Path(args.valid).resolve()),
        "source_test": str(Path(args.test).resolve()),
        "presplit": True,
        # run_backbone.py reads this to decide whether a sequential backbone is
        # allowed. Leave-last-out is a temporal split, so SASRec is fine.
        "split": "leave_last_out_given",
        "k_core": args.k_core,
        "partition": args.partition,
        "min_rating": 0.0,
        "seed": None,
        "n_interactions_kept": int(len(train) + len(valid) + len(test)),
        "n_users": n_users,
        "n_items": int(len(universe)),
        "density": float(
            (len(train) + len(valid) + len(test)) / (n_users * max(1, len(universe)))
        ),
        "n_train": int(len(train)),
        "n_valid": int(len(valid)),
        "n_test": int(len(test)),
        "n_test_items_per_user_mean": float(test_per_user),
        "n_items_head": int((stats["group"] == "head").sum()),
        "n_items_mid": int((stats["group"] == "mid").sum()),
        "n_items_tail": int((stats["group"] == "tail").sum()),
        "tail_share_of_train_interactions": float(train[ITEM].isin(tail_items).mean()),
        "n_test_interactions_on_tail": int(len(test_tail)),
        "n_users_with_tail_test_item": int(test_tail[USER].nunique()),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n" + json.dumps(meta, indent=2))
    print(f"\nwritten to {out.resolve()}")

    # A 5 percent edit budget on a small dataset is a handful of interactions,
    # and Gini over a few hundred items is mostly noise. Better to hear it now
    # than after the grid has run.
    budget = int(round(len(train) * 0.05))
    if len(train) < 50_000 or len(universe) < 1_000:
        print(
            f"\nWARNING: this is a small dataset. {len(train):,} training "
            f"interactions over {len(universe):,} items means a 5 percent edit "
            f"budget is only {budget:,} interactions, and the exposure metrics "
            f"(Gini, Coverage) rest on a catalogue too small for the "
            f"differences between conditions to rise above noise. Consider a "
            f"larger category."
        )
    if meta["n_users_with_tail_test_item"] < 0.1 * meta["n_users"]:
        print(
            "\nWARNING: fewer than 10 percent of users have a tail item in the "
            "test set. Tail-Recall will rest on a small subpopulation; report "
            "its support alongside the value."
        )


if __name__ == "__main__":
    main()
