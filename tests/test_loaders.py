"""Tests for reading the raw interaction files of each dataset we use.

MovieLens and Amazon ship in three different layouts and getting one of them
silently wrong is the kind of bug that produces plausible numbers from the wrong
data, so each layout is checked against a known small file.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prepare_data import ITEM, RATING, TIME, USER, load_raw  # noqa: E402


def test_movielens_1m_dat(tmp_path):
    """ML-1M: :: separated, no header, user::item::rating::time."""
    path = tmp_path / "ratings.dat"
    path.write_text("1::1193::5::978300760\n1::661::3::978302109\n", encoding="utf-8")

    frame = load_raw(path)

    assert list(frame.columns) == [USER, ITEM, RATING, TIME]
    assert len(frame) == 2
    # ids come back as strings on purpose, see ID_DTYPE
    assert frame.iloc[0][USER] == "1"
    assert frame.iloc[0][ITEM] == "1193"
    assert frame.iloc[1][TIME] == 978302109


def test_movielens_20m_csv_with_camelcase_header(tmp_path):
    path = tmp_path / "ratings.csv"
    path.write_text(
        "userId,movieId,rating,timestamp\n1,296,5.0,1147880044\n2,306,3.5,1147868817\n",
        encoding="utf-8",
    )

    frame = load_raw(path)

    assert list(frame.columns) == [USER, ITEM, RATING, TIME]
    assert frame.iloc[0][ITEM] == "296"
    assert frame.iloc[1][RATING] == pytest.approx(3.5)


def test_amazon_2014_ratings_only_csv_is_headerless(tmp_path):
    """Amazon 2014 (SNAP ratings_*.csv): headerless, user,item,rating,time.

    This generation's order matches the positional default, which is why it is
    read correctly with no flags. The 2018 generation below does not.
    """
    path = tmp_path / "ratings_Beauty.csv"
    path.write_text(
        "A39HTATAQ9V7YF,0205616461,5.0,1369699200\n"
        "A3JM6GV9MNOF9X,0558925278,3.0,1355443200\n",
        encoding="utf-8",
    )

    frame = load_raw(path)

    assert len(frame) == 2, "the first row must not be eaten as a header"
    assert frame.iloc[0][USER] == "A39HTATAQ9V7YF"
    assert frame.iloc[0][ITEM] == "0205616461"
    assert frame.iloc[0][RATING] == pytest.approx(5.0)


def test_amazon_2018_ratings_only_csv_is_reversed(tmp_path):
    """Amazon 2018 (amazon_v2) ships item,user,rating,timestamp.

    The documentation for that release says "only (item,user,rating,timestamp)
    tuples", the reverse of the 2014 files. Both columns are opaque
    alphanumeric strings, so nothing in the pipeline can notice the swap: it
    runs to completion with users and items exchanged and produces a results
    table that looks entirely normal. --columns is the only fix, which is why
    load_raw prints what it decided.
    """
    path = tmp_path / "Beauty.csv"
    path.write_text(
        "0205616461,A39HTATAQ9V7YF,5.0,1369699200\n"
        "0558925278,A3JM6GV9MNOF9X,3.0,1355443200\n",
        encoding="utf-8",
    )

    frame = load_raw(path, columns=["item_id", "user_id", "rating", "timestamp"])

    assert frame.iloc[0][USER] == "A39HTATAQ9V7YF"
    assert frame.iloc[0][ITEM] == "0205616461"


def test_the_positional_default_would_swap_a_2018_file(tmp_path):
    """Pins down what goes wrong, so the guard above is not deleted as noise."""
    path = tmp_path / "Beauty.csv"
    path.write_text(
        "0205616461,A39HTATAQ9V7YF,5.0,1369699200\n"
        "0558925278,A3JM6GV9MNOF9X,3.0,1355443200\n",
        encoding="utf-8",
    )

    frame = load_raw(path)

    # No error, no warning, just the wrong columns. This is the failure mode.
    assert frame.iloc[0][USER] == "0205616461"
    assert frame.iloc[0][ITEM] == "A39HTATAQ9V7YF"


def test_amazon_2023_rating_only_gzip_with_parent_asin_header(tmp_path):
    """Amazon Reviews 2023: gzipped, headed user_id,parent_asin,rating,timestamp.

    Two things had to be added for this one. parent_asin was not in the alias
    table, so the file failed with a missing item_id column; and the header
    sniffing read the file itself, so gzip bytes came back as two lines of
    binary noise whose numeric shapes happened to differ and the first real
    interaction was discarded as a header.
    """
    import gzip

    path = tmp_path / "All_Beauty.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("user_id,parent_asin,rating,timestamp\n")
        handle.write("AGKHLEW2SOWHNMFQIJGBECAF7INQ,0205616461,5.0,1588687728923\n")
        handle.write("AGKHLEW2SOWHNMFQIJGBECAF7INQ,B07JW9H4J1,4.0,1588687728999\n")

    frame = load_raw(path)

    assert len(frame) == 2, "the gzip header row must be handled, not guessed at"
    assert frame.iloc[0][USER] == "AGKHLEW2SOWHNMFQIJGBECAF7INQ"
    assert frame.iloc[0][ITEM] == "0205616461", "the leading zero must survive"
    assert frame.iloc[1][ITEM] == "B07JW9H4J1"


def test_a_headerless_gzip_is_detected_as_headerless(tmp_path):
    """The gzip fix must not flip the other way and invent a header."""
    import gzip

    path = tmp_path / "ratings.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("A39HTATAQ9V7YF,0205616461,5.0,1369699200\n")
        handle.write("A3JM6GV9MNOF9X,0558925278,3.0,1355443200\n")

    frame = load_raw(path)

    assert len(frame) == 2
    assert frame.iloc[0][USER] == "A39HTATAQ9V7YF"


def test_explicit_columns_override_everything(tmp_path):
    path = tmp_path / "odd.csv"
    path.write_text("7,2024,42,0.5\n8,2025,43,1.5\n", encoding="utf-8")

    frame = load_raw(path, columns=["user_id", "timestamp", "item_id", "rating"])

    assert frame.iloc[0][USER] == "7"
    assert frame.iloc[0][TIME] == 2024
    assert frame.iloc[0][ITEM] == "42"
    assert frame.iloc[0][RATING] == pytest.approx(0.5)


def test_missing_rating_column_is_filled_with_one(tmp_path):
    path = tmp_path / "implicit.csv"
    path.write_text("1,10,100\n2,11,200\n", encoding="utf-8")

    frame = load_raw(path, columns=["user_id", "item_id", "timestamp"])

    assert (frame[RATING] == 1.0).all()
    assert list(frame.columns) == [USER, ITEM, RATING, TIME]


def test_unparseable_file_names_the_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")

    with pytest.raises(SystemExit) as caught:
        load_raw(path)

    message = str(caught.value)
    assert "--columns" in message


def test_string_ids_are_not_mistaken_for_a_header(tmp_path):
    # Every row starts with a non numeric id, as the Amazon files do. Comparing
    # row one against row two is what stops the first interaction being eaten.
    path = tmp_path / "string_ids.csv"
    path.write_text("userX,itemY,5,100\nuserZ,itemW,4,200\n", encoding="utf-8")

    assert len(load_raw(path)) == 2


def test_header_can_be_forced_off(tmp_path):
    path = tmp_path / "forced.csv"
    path.write_text(
        "user_id,item_id,rating,timestamp\n1,10,5,100\n2,11,4,200\n", encoding="utf-8"
    )

    auto = load_raw(path)
    forced = load_raw(path, columns=["user_id", "item_id", "rating", "timestamp"], header="no")

    assert len(auto) == 2, "auto detects the header and skips it"
    assert len(forced) == 3, "header=no reads the header row as data"


def test_single_row_file_has_no_header(tmp_path):
    path = tmp_path / "one.csv"
    path.write_text("1,10,5,100\n", encoding="utf-8")

    assert len(load_raw(path)) == 1


def test_leading_zeros_in_item_ids_survive(tmp_path):
    """An Amazon ASIN read as a number loses its leading zero and collides."""
    path = tmp_path / "asins.csv"
    path.write_text(
        "userA,0205616461,5.0,100\nuserB,205616461,4.0,200\n", encoding="utf-8"
    )

    frame = load_raw(path)

    assert frame[ITEM].tolist() == ["0205616461", "205616461"]
    assert frame[ITEM].nunique() == 2, "these are two different products"


def test_numeric_columns_are_still_numeric(tmp_path):
    path = tmp_path / "ml.dat"
    path.write_text("1::1193::5::978300760\n", encoding="utf-8")

    frame = load_raw(path)

    assert pd.api.types.is_numeric_dtype(frame[RATING])
    assert pd.api.types.is_numeric_dtype(frame[TIME])
    assert not pd.api.types.is_numeric_dtype(frame[USER])


# --------------------------------------------------------------------------- #
# prepare_data end to end behaviour that is easy to break silently
# --------------------------------------------------------------------------- #

def _prepare(tmp_path, rows, **flags):
    """Run the real prepare_data.py on a tiny file and return its outputs."""
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    raw = tmp_path / "ratings.dat"
    raw.write_text("".join(f"{u}::{i}::{r}::{t}\n" for u, i, r, t in rows), encoding="utf-8")
    out = tmp_path / "out"
    cmd = [sys.executable, str(root / "src" / "prepare_data.py"),
           "--raw", str(raw), "--out", str(out), "--k_core", "1"]
    for key, value in flags.items():
        cmd += [f"--{key}", str(value)]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=root)
    assert result.returncode == 0, result.stderr[-2000:]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    frames = {name: pd.read_csv(out / f"{name}.csv", dtype={"user_id": str, "item_id": str})
              for name in ("train", "valid", "test", "item_stats")}
    return meta, frames


def test_duplicate_pairs_keep_the_most_recent_rating(tmp_path):
    rows = [(1, 10, 5, 300), (1, 10, 1, 100), (1, 11, 3, 200),
            (1, 12, 4, 400), (2, 10, 2, 150), (2, 11, 5, 250), (2, 12, 1, 350)]
    meta, frames = _prepare(tmp_path, rows)

    every = pd.concat(frames[n] for n in ("train", "valid", "test"))
    kept = every[(every["user_id"] == "1") & (every["item_id"] == "10")]
    assert len(kept) == 1, "the duplicated pair must collapse to one row"
    assert kept.iloc[0]["rating"] == 5, "the rating at the later timestamp wins"
    assert meta["n_interactions_kept"] == 6


def test_tied_timestamps_keep_their_original_file_order(tmp_path):
    """The split must not depend on a sort introduced for deduplication.

    MovieLens has many interactions sharing a timestamp. The per user split
    sorts by (user, time) with a stable sort, so anything that reorders the rows
    beforehand moves the train/test boundary for those users and silently breaks
    comparability with results recorded earlier.
    """
    # Items are listed in descending id order, all at the same timestamp, so a
    # sort by item id would reverse them.
    rows = [(1, i, 5, 1000) for i in (50, 40, 30, 20, 10)]
    rows += [(2, i, 5, 1000) for i in (55, 45, 35, 25, 15)]
    _, frames = _prepare(tmp_path, rows)

    user1 = frames["train"][frames["train"]["user_id"] == "1"]["item_id"].tolist()
    assert user1 == ["50", "40", "30", "20"][: len(user1)], (
        "training rows for a user with tied timestamps must follow file order"
    )


def test_test_split_is_the_most_recent_interactions(tmp_path):
    rows = [(1, i, 5, 100 * i) for i in range(1, 11)]
    _, frames = _prepare(tmp_path, rows)

    latest_train = frames["train"]["timestamp"].max()
    earliest_test = frames["test"]["timestamp"].min()
    assert earliest_test > latest_train, "a temporal split must not leak the future"


def test_popularity_is_counted_on_train_only(tmp_path):
    rows = [(u, 10, 5, u * 10) for u in range(1, 11)]          # item 10: 10 users
    rows += [(u, 20, 5, 500 + u) for u in range(1, 4)]          # item 20: 3 users
    _, frames = _prepare(tmp_path, rows)

    stats = frames["item_stats"].set_index("item_id")["train_count"]
    train = frames["train"]["item_id"].value_counts()
    for item, count in stats.items():
        assert count == train.get(item, 0), (
            f"item {item}: item_stats says {count}, train.csv holds {train.get(item, 0)}"
        )
