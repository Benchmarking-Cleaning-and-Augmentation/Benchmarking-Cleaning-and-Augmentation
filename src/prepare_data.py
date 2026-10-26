"""Build the fixed experimental substrate from raw MovieLens data.

Everything that must stay identical across every experimental condition is
produced exactly once, here:

* the train / validation / test split,
* the item popularity counts, measured on the training split *before* any
  intervention is applied,
* the head / mid / tail partition derived from those counts,
* the item universe used as the denominator of Catalog Coverage.

Downstream scripts read these files and never recompute them. That is the whole
point: if popularity were recomputed after a cleaning or augmentation step, the
reported bias numbers would move simply because the yardstick moved.

Usage
-----
    python src/prepare_data.py --raw data/raw/ml-1m/ratings.dat --out data/ml1m

Options worth knowing about
---------------------------
--min_rating    Treat a rating as a positive interaction only at or above this
                value. 0 keeps every rating, which is the usual implicit
                feedback convention for MovieLens. 4 is also common in the
                popularity bias literature. The choice changes every number
                downstream, so it is recorded in meta.json.
--k_core        Iteratively drop users and items with fewer than this many
                interactions. 5 is the common default.
--partition     "two"   head = top 20 percent of items by popularity,
                        tail = the remaining 80 percent.
                "three" head = top 20 percent, mid = next 60 percent,
                        tail = bottom 20 percent.
                Tail-Recall and APLT use whichever tail this defines, so the
                two modes are not comparable with each other.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

USER = "user_id"
ITEM = "item_id"
TIME = "timestamp"
RATING = "rating"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

# Column names seen in the wild, mapped to the names this pipeline uses.
_ALIASES = {
    "userid": USER,
    "user_id": USER,
    "user": USER,
    "reviewerid": USER,
    "movieid": ITEM,
    "item_id": ITEM,
    "itemid": ITEM,
    "item": ITEM,
    "productid": ITEM,
    "product_id": ITEM,
    "asin": ITEM,
    # The Amazon Reviews 2023 rating-only files head their item column
    # parent_asin, which groups variants (size, colour) of one product.
    "parent_asin": ITEM,
    "rating": RATING,
    "overall": RATING,
    "score": RATING,
    "timestamp": TIME,
    "unixreviewtime": TIME,
    "time": TIME,
}


def _open_text(path: Path):
    """Open a text file, transparently decompressing a .gz.

    The Amazon Reviews 2023 rating-only files ship as .csv.gz. pandas handles
    that by extension, but the header sniffing below reads the file itself, and
    reading gzip bytes as latin-1 text produces two lines of binary noise whose
    numeric shapes happen to differ, so the first real interaction would be
    discarded as a header.
    """
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="latin-1")
    return path.open("r", encoding="latin-1")


def _numeric_shape(line: str, sep: str) -> list[bool]:
    """Which fields of this line parse as numbers."""
    fields = line.split(sep)
    shape = []
    for field in fields:
        try:
            float(field)
            shape.append(True)
        except ValueError:
            shape.append(False)
    return shape


def _looks_like_header(path: Path, sep: str) -> bool:
    """Decide whether the first row is a header by comparing it with the second.

    Checking only the first row does not work. The Amazon files are headerless
    but start with a string user id, so a "first field is not a number" rule
    calls their first interaction a header and silently drops it. Two rows of
    data always share the same pattern of numeric and non numeric fields, while
    a header differs from the row beneath it, which separates the cases
    reliably for every layout this project reads.
    """
    rows = _first_lines(path, 2)
    if len(rows) < 2:
        return False
    return _numeric_shape(rows[0], sep) != _numeric_shape(rows[1], sep)


def _first_lines(path: Path, count: int) -> list[str]:
    """The first ``count`` non-blank lines, stripped."""
    rows: list[str] = []
    with _open_text(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(line)
            if len(rows) == count:
                break
    return rows


def report_parse(
    path: Path, sep: str, has_header: bool, names_from: str, frame: pd.DataFrame
) -> None:
    """Print what the parser decided, and the first rows it produced.

    This exists because of one failure that nothing can detect automatically.
    The Amazon ratings-only files come in three generations with two different
    column orders:

        2014 (SNAP ratings_*.csv)   user, item, rating, timestamp
        2018 (amazon_v2)            item, user, rating, timestamp
        2023 (0core/rating_only)    header: user_id, parent_asin, rating, ...

    The 2018 order is reversed relative to the positional default below. Both
    columns are opaque alphanumeric strings, so a swap is not detectable from
    the values: every stage downstream runs happily with users and items
    exchanged and produces a results table that looks completely normal.

    No heuristic can settle it either, because there is no universal relation
    between the number of users and the number of items (MovieLens-1M has more
    users than items, Amazon Beauty has five times more users than items).

    So the decision is printed instead, next to real rows, at the moment it is
    made. One glance at whether the user_id column holds ``A3SGXH7AUHU8GW`` or
    ``0205616461`` settles it in a second, and ``--columns`` overrides it.
    """
    print(f"parsing {path.name}")
    print(f"  separator            {sep!r}")
    print(f"  header row           {'yes' if has_header else 'no'}")
    print(f"  column names from    {names_from}")
    print(f"  columns found        {list(frame.columns)}")
    print("\n  first rows as parsed:")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for line in frame.head(3).to_string(index=False).splitlines():
            print(f"    {line}")
    print(
        "\n  CHECK THIS: does user_id hold user ids and item_id hold item ids?\n"
        "  The Amazon 2018 ratings files are item,user,rating,timestamp, the\n"
        "  reverse of the default assumed for a headerless file. A swap cannot\n"
        "  be detected from the values and nothing downstream will fail.\n"
        "  If they are swapped, pass:\n"
        "    --columns item_id,user_id,rating,timestamp\n"
    )


def load_raw(
    path: Path,
    sep: str | None = None,
    columns: list[str] | None = None,
    header: str = "auto",
) -> pd.DataFrame:
    """Read an interaction file into user_id, item_id, rating, timestamp.

    Handles the three layouts this project needs without special casing each
    dataset:

    * MovieLens-1M ``ratings.dat``, which is ``::`` separated and headerless.
    * MovieLens-20M/25M ``ratings.csv``, which has a header using camelCase
      names.
    * The Amazon review "ratings only" files (Beauty, Video Games and the rest),
      which are headerless CSVs whose column order is user, item, rating, time.

    Parameters
    ----------
    sep
        Field separator. Defaults to ``::`` for a .dat file and ``,`` otherwise.
    columns
        Column names in file order, for a headerless file. Pass this whenever
        the file has no header or its header uses names not in ``_ALIASES``.
        ``rating`` may be omitted, in which case every interaction is treated as
        a positive with rating 1.
    header
        ``auto`` infers from the file, ``yes`` forces a header row, ``no``
        forces headerless. ``auto`` compares the first two rows: two rows of
        data share the same pattern of numeric and non numeric fields, while a
        header differs from the row beneath it. See ``_looks_like_header`` for
        why the simpler "is the first field a number" rule is wrong on the
        Amazon files.
    """
    path = Path(path)
    if sep is None:
        sep = "::" if path.suffix == ".dat" else ","
    engine = "python" if len(sep) > 1 else "c"

    if header == "auto":
        has_header = _looks_like_header(path, sep)
    else:
        has_header = header == "yes"

    # Everything is read as text and only the numeric columns are converted
    # afterwards. Letting pandas infer types turns an Amazon ASIN such as
    # 0205616461 into the integer 205616461, which silently merges it with a
    # different item whose id has no leading zero.
    if columns:
        names_from = "--columns"
        frame = pd.read_csv(
            path,
            sep=sep,
            engine=engine,
            names=columns,
            header=0 if has_header else None,
            encoding="latin-1",
            dtype=str,
        )
    elif has_header:
        names_from = "the file's own header"
        frame = pd.read_csv(path, sep=sep, engine=engine, encoding="latin-1", dtype=str)
        frame = frame.rename(columns={c: _ALIASES.get(str(c).lower(), c) for c in frame.columns})
    else:
        # Headerless and no column names given: assume the near universal order.
        names_from = "the positional default (user, item, rating, timestamp)"
        frame = pd.read_csv(
            path,
            sep=sep,
            engine=engine,
            names=[USER, ITEM, RATING, TIME],
            header=None,
            encoding="latin-1",
            usecols=[0, 1, 2, 3],
            dtype=str,
        )

    report_parse(path, sep, has_header, names_from, frame)

    if RATING not in frame.columns:
        frame[RATING] = "1.0"
    for numeric in (RATING, TIME):
        if numeric in frame.columns:
            frame[numeric] = pd.to_numeric(frame[numeric], errors="coerce")
    missing = [c for c in (USER, ITEM, TIME) if c not in frame.columns]
    if missing:
        raise SystemExit(
            f"{path} is missing column(s) {missing} after parsing. "
            f"Columns found: {list(frame.columns)}. "
            f"Pass --columns to name them in file order, for example "
            f"--columns user_id,item_id,rating,timestamp"
        )
    return frame[[USER, ITEM, RATING, TIME]]


def apply_k_core(frame: pd.DataFrame, k: int) -> pd.DataFrame:
    """Iteratively remove users and items with fewer than k interactions."""
    if k <= 1:
        return frame
    current = frame
    while True:
        user_counts = current[USER].value_counts()
        item_counts = current[ITEM].value_counts()
        keep_users = user_counts[user_counts >= k].index
        keep_items = item_counts[item_counts >= k].index
        filtered = current[
            current[USER].isin(keep_users) & current[ITEM].isin(keep_items)
        ]
        if len(filtered) == len(current):
            return filtered.reset_index(drop=True)
        current = filtered


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #

def split_per_user(
    frame: pd.DataFrame,
    ratios=(0.8, 0.1, 0.1),
    mode: str = "temporal",
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Split each user's interactions into train / valid / test.

    "temporal" orders each user's interactions by timestamp and takes the last
    slice as test, which is the convention sequential models require and which
    avoids leaking future interactions into training. "random" shuffles instead.

    Users with fewer than three interactions after filtering cannot be split
    three ways; they are placed entirely in train and reported in meta.json.
    """
    train_parts, valid_parts, test_parts = [], [], []
    too_small = 0

    if mode == "temporal":
        ordered = frame.sort_values([USER, TIME], kind="mergesort")
    else:
        shuffled = frame.sample(frac=1.0, random_state=seed)
        ordered = shuffled.sort_values([USER], kind="mergesort")

    for _, group in ordered.groupby(USER, sort=False):
        n = len(group)
        if n < 3:
            too_small += 1
            train_parts.append(group)
            continue
        n_train = max(1, int(round(n * ratios[0])))
        n_valid = max(1, int(round(n * ratios[1])))
        if n_train + n_valid >= n:
            n_valid = 1
            n_train = n - 2
        train_parts.append(group.iloc[:n_train])
        valid_parts.append(group.iloc[n_train : n_train + n_valid])
        test_parts.append(group.iloc[n_train + n_valid :])

    def concat(parts):
        if not parts:
            return frame.iloc[0:0].copy()
        return pd.concat(parts, ignore_index=True)

    return concat(train_parts), concat(valid_parts), concat(test_parts), too_small


# --------------------------------------------------------------------------- #
# Popularity and partitions
# --------------------------------------------------------------------------- #

def build_item_stats(
    train: pd.DataFrame, universe: list, partition: str
) -> pd.DataFrame:
    """Count popularity on the training split and assign each item a group.

    Items in the universe that never appear in train receive a count of zero and
    fall into the tail. Ties are broken by item id so that the partition is
    deterministic across machines.
    """
    counts = train[ITEM].value_counts()
    stats = pd.DataFrame({ITEM: universe})
    stats["train_count"] = stats[ITEM].map(counts).fillna(0).astype("int64")
    stats = stats.sort_values(
        ["train_count", ITEM], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    stats["pop_rank"] = np.arange(1, len(stats) + 1)

    n = len(stats)
    if partition == "two":
        head_end = int(round(n * 0.2))
        groups = np.where(stats["pop_rank"] <= head_end, "head", "tail")
    elif partition == "three":
        head_end = int(round(n * 0.2))
        mid_end = int(round(n * 0.8))
        groups = np.where(
            stats["pop_rank"] <= head_end,
            "head",
            np.where(stats["pop_rank"] <= mid_end, "mid", "tail"),
        )
    else:
        raise ValueError(f"unknown partition mode: {partition}")

    stats["group"] = groups
    return stats


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, help="path to the raw interaction file")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument(
        "--sep", default=None, help="field separator (default: :: for .dat, comma otherwise)"
    )
    parser.add_argument(
        "--columns",
        default=None,
        help="comma separated column names in file order, for a headerless file "
        "(e.g. user_id,item_id,rating,timestamp)",
    )
    parser.add_argument("--header", choices=["auto", "yes", "no"], default="auto")
    parser.add_argument("--min_rating", type=float, default=0.0)
    parser.add_argument("--k_core", type=int, default=5)
    parser.add_argument("--split", choices=["temporal", "random"], default="temporal")
    parser.add_argument("--partition", choices=["two", "three"], default="two")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    raw = load_raw(
        Path(args.raw),
        sep=args.sep,
        columns=[c.strip() for c in args.columns.split(",")] if args.columns else None,
        header=args.header,
    )
    n_raw = len(raw)

    if args.min_rating > 0:
        raw = raw[raw[RATING] >= args.min_rating]

    # Deduplicate on the most recent rating of a pair, then put the rows back in
    # their original order.
    #
    # "keep last" on the raw frame would mean last in file order, which is
    # arbitrary for a general CSV, so the frame is sorted by time first. The
    # sort is undone immediately afterwards on purpose: the per user split sorts
    # by (user, time) with a stable sort, so leaving the rows reordered would
    # change how interactions sharing a timestamp are ordered, and MovieLens has
    # a great many of those. That would move the train/test boundary for those
    # users and silently break comparability with results recorded earlier.
    raw = raw.sort_values([USER, ITEM, TIME], kind="mergesort")
    raw = raw.drop_duplicates(subset=[USER, ITEM], keep="last")
    raw = raw.sort_index(kind="mergesort")
    filtered = apply_k_core(raw, args.k_core)

    universe = sorted(filtered[ITEM].unique().tolist())

    train, valid, test, too_small = split_per_user(
        filtered, mode=args.split, seed=args.seed
    )
    stats = build_item_stats(train, universe, args.partition)

    train.to_csv(out / "train.csv", index=False)
    valid.to_csv(out / "valid.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    stats.to_csv(out / "item_stats.csv", index=False)

    tail_items = set(stats.loc[stats["group"] == "tail", ITEM])
    test_tail = test[test[ITEM].isin(tail_items)]

    meta = {
        "source": str(Path(args.raw).resolve()),
        "sep": args.sep,
        "columns": args.columns,
        "header": args.header,
        "min_rating": args.min_rating,
        "k_core": args.k_core,
        "split": args.split,
        "partition": args.partition,
        "seed": args.seed,
        "n_interactions_raw": int(n_raw),
        "n_interactions_kept": int(len(filtered)),
        "n_users": int(filtered[USER].nunique()),
        "n_items": int(len(universe)),
        "density": float(
            len(filtered) / (filtered[USER].nunique() * max(1, len(universe)))
        ),
        "n_train": int(len(train)),
        "n_valid": int(len(valid)),
        "n_test": int(len(test)),
        "n_users_too_small_to_split": int(too_small),
        "n_items_head": int((stats["group"] == "head").sum()),
        "n_items_mid": int((stats["group"] == "mid").sum()),
        "n_items_tail": int((stats["group"] == "tail").sum()),
        "tail_share_of_train_interactions": float(
            train[ITEM].isin(tail_items).mean()
        ),
        "n_test_interactions_on_tail": int(len(test_tail)),
        "n_users_with_tail_test_item": int(test_tail[USER].nunique()),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(json.dumps(meta, indent=2))
    print(f"\nwritten to {out.resolve()}")
    if meta["n_users_with_tail_test_item"] < 0.1 * meta["n_users"]:
        print(
            "\nWARNING: fewer than 10 percent of users have a tail item in the test "
            "set. Tail-Recall will rest on a small subpopulation; report its "
            "support alongside the value."
        )


if __name__ == "__main__":
    main()
