"""Tests for consuming a benchmark that ships its own train/valid/test splits.

Built for the Amazon Reviews 2023 5-core leave-last-out files. The property
that matters most is the dull one: the given splits must come out the other
side unchanged. Re-splitting them would put this study on a different dataset
from every published number it wants to sit next to, and nothing would fail.
"""

import gzip
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import prepare_presplit  # noqa: E402
from prepare_data import ITEM, TIME, USER  # noqa: E402

ID_DTYPE = {"user_id": str, "item_id": str}


# --------------------------------------------------------------------------- #
# Fixture: the real file layout, in miniature
# --------------------------------------------------------------------------- #

def write_amazon(directory: Path, name: str, per_user: dict) -> None:
    """Write {name}.{split}.csv.gz in the 2023 benchmark's exact layout.

    ``per_user`` maps a user to their chronological item list. The split follows
    the benchmark's rule: train is the first N-2, valid the (N-1)th, test the
    Nth, and each row carries the user's history before that point.
    """
    rows = {"train": [], "valid": [], "test": []}
    time = 1_500_000_000
    for user, items in per_user.items():
        n = len(items)
        for position, item in enumerate(items):
            time += 1
            record = (user, item, 5.0, time, " ".join(items[:position]))
            if position < n - 2:
                rows["train"].append(record)
            elif position == n - 2:
                rows["valid"].append(record)
            else:
                rows["test"].append(record)

    for split, records in rows.items():
        path = directory / f"{name}.{split}.csv.gz"
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write("user_id,parent_asin,rating,timestamp,history\n")
            for user, item, rating, stamp, history in records:
                handle.write(f"{user},{item},{rating},{stamp},{history}\n")


@pytest.fixture
def amazon(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    # 0205616461 has a leading zero, the hazard that forces string ids.
    # B0TESTONLY appears only in a test row, so it must still count against
    # Catalog Coverage.
    write_amazon(raw, "Fake", {
        "AUSER1": ["0205616461", "B001", "B002", "B003", "B004", "B005"],
        "AUSER2": ["B001", "B002", "B006", "B007", "B0TESTONLY"],
        "AUSER3": ["B002", "B003", "B001", "B008", "B009"],
    })
    out = tmp_path / "data"
    result = subprocess.run(
        [
            sys.executable, str(SRC / "prepare_presplit.py"),
            "--train", str(raw / "Fake.train.csv.gz"),
            "--valid", str(raw / "Fake.valid.csv.gz"),
            "--test", str(raw / "Fake.test.csv.gz"),
            "--out", str(out),
        ],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return out, result.stdout


# --------------------------------------------------------------------------- #

def test_the_given_splits_come_out_unchanged(amazon):
    """The whole reason this script exists."""
    out, _ = amazon
    train = pd.read_csv(out / "train.csv", dtype=ID_DTYPE)
    valid = pd.read_csv(out / "valid.csv", dtype=ID_DTYPE)
    test = pd.read_csv(out / "test.csv", dtype=ID_DTYPE)

    # 6 + 5 + 5 = 16 interactions, two per user held out
    assert len(train) == 16 - 6
    assert len(valid) == 3
    assert len(test) == 3


def test_leave_last_out_gives_every_user_exactly_one_test_item(amazon):
    """Which makes Recall@K a hit rate; worth seeing in meta.json."""
    out, _ = amazon
    test = pd.read_csv(out / "test.csv", dtype=ID_DTYPE)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))

    assert len(test) == test[USER].nunique()
    assert meta["n_test_items_per_user_mean"] == pytest.approx(1.0)


def test_the_item_universe_includes_items_only_seen_in_test(amazon):
    """Coverage's denominator must not shrink to what the model could learn."""
    out, _ = amazon
    stats = pd.read_csv(out / "item_stats.csv", dtype=ID_DTYPE)

    assert "B0TESTONLY" in set(stats[ITEM])
    # never in train, so popularity zero, so tail
    row = stats[stats[ITEM] == "B0TESTONLY"].iloc[0]
    assert row["train_count"] == 0
    assert row["group"] == "tail"


def test_popularity_is_counted_on_the_training_split_only(amazon):
    out, _ = amazon
    train = pd.read_csv(out / "train.csv", dtype=ID_DTYPE)
    stats = pd.read_csv(out / "item_stats.csv", dtype=ID_DTYPE)

    counts = train[ITEM].value_counts()
    for item, expected in counts.items():
        actual = stats.loc[stats[ITEM] == item, "train_count"].iloc[0]
        assert actual == expected


def test_leading_zeros_in_parent_asin_survive(amazon):
    """Read as a number, 0205616461 becomes 205616461 and merges with another item."""
    out, _ = amazon
    stats = pd.read_csv(out / "item_stats.csv", dtype=ID_DTYPE)

    assert "0205616461" in set(stats[ITEM])


def test_the_split_mode_is_recorded_so_sasrec_is_allowed(amazon):
    """leave-last-out is chronological, so a sequential backbone is fine on it."""
    out, _ = amazon
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))

    assert meta["split"] == "leave_last_out_given"
    assert meta["presplit"] is True

    import importlib.util

    spec = importlib.util.spec_from_file_location("run_backbone", SRC / "run_backbone.py")
    backbone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backbone)

    assert meta["split"] in backbone.TEMPORAL_SPLITS
    backbone.require_temporal_split(out, "SASRec")  # must not raise


def test_the_history_column_is_cross_checked(amazon):
    _, stdout = amazon

    assert "history cross-check" in stdout
    assert "all reconstructed histories match" in stdout


def test_a_disagreeing_history_column_stops_the_run(tmp_path):
    """The cross-check has to be able to fail, or it is decoration.

    Two independent constructions of the same histories is the strongest check
    available on real data. If ours disagrees with the benchmark's, a
    sequential backbone would train on something other than the published task.
    """
    raw = tmp_path / "raw"
    raw.mkdir()
    write_amazon(raw, "Fake", {
        "AUSER1": ["B001", "B002", "B003", "B004", "B005"],
        "AUSER2": ["B001", "B002", "B006", "B007", "B008"],
    })

    # corrupt only the shipped history of the test rows
    path = raw / "Fake.test.csv.gz"
    lines = gzip.open(path, "rt", encoding="utf-8").read().splitlines()
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(lines[0] + "\n")
        for line in lines[1:]:
            parts = line.split(",")
            parts[-1] = "B999 B998 B997"
            handle.write(",".join(parts) + "\n")

    result = subprocess.run(
        [
            sys.executable, str(SRC / "prepare_presplit.py"),
            "--train", str(raw / "Fake.train.csv.gz"),
            "--valid", str(raw / "Fake.valid.csv.gz"),
            "--test", str(raw / "Fake.test.csv.gz"),
            "--out", str(tmp_path / "data"),
        ],
        capture_output=True, text=True,
    )

    assert result.returncode != 0
    assert "history cross-check failed" in result.stdout + result.stderr


def test_our_sequence_builder_agrees_with_the_shipped_history(amazon):
    """The same check as a unit test, straight against sequences.py."""
    out, _ = amazon
    import sequences

    train = pd.read_csv(out / "train.csv", dtype=ID_DTYPE)
    valid = pd.read_csv(out / "valid.csv", dtype=ID_DTYPE)
    test = pd.read_csv(out / "test.csv", dtype=ID_DTYPE)

    built = sequences.build_sequences(train, valid, test, max_len=50)
    histories = dict(zip(built["test"][USER], built["test"][sequences.SEQ]))

    # AUSER1's chronological list is 0205616461, B001..B005; train is the first
    # four, valid is B004, test is B005, so the test input history is the first
    # five in order.
    assert histories["AUSER1"] == ["0205616461", "B001", "B002", "B003", "B004"]


def test_small_datasets_are_called_out(amazon):
    """All_Beauty 5-core is 253 users; a 5 percent budget there is ~100 edits."""
    _, stdout = amazon

    assert "small dataset" in stdout
