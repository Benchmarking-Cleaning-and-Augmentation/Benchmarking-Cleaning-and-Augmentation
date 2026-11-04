"""Tests for the sequence tables a sequential backbone is trained on.

Everything here protects one of two properties.

The first is **no leakage**. A sequential model is handed a history and asked
what comes next, so a single test item left inside a history turns the task into
copying rather than predicting. That failure does not raise; it shows up as a
suspiciously good Recall that nobody can explain.

The second is **comparability**. SASRec is only worth adding if its numbers can
sit in the same table as BPR's. That requires one recommendation list per user,
exactly as the general backbones produce, because Coverage and Gini are counted
over lists. A test frame expanded one row per interaction would give SASRec
sixteen times as many lists on the same data and quietly make every exposure
metric incomparable.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import sequences  # noqa: E402
from sequences import ITEM, SEQ, TIME, USER  # noqa: E402


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

def frame(rows):
    """rows: (user, item, timestamp)."""
    return pd.DataFrame(rows, columns=[USER, ITEM, TIME])


@pytest.fixture
def splits():
    """Two users with a clean leave-two-out shape, plus shuffled input order.

    The rows are deliberately not in timestamp order in the file, because
    ``ordered_histories`` is what is supposed to put them in order and a
    fixture already sorted would never notice if it stopped.
    """
    train = frame(
        [
            ("u1", "i3", 30), ("u1", "i1", 10), ("u1", "i2", 20), ("u1", "i4", 40),
            ("u2", "j2", 25), ("u2", "j1", 15), ("u2", "j3", 35),
        ]
    )
    valid = frame([("u1", "i5", 50), ("u2", "j4", 45)])
    test = frame([("u1", "i6", 60), ("u1", "i7", 70), ("u2", "j5", 55)])
    return train, valid, test


# --------------------------------------------------------------------------- #
# ordered_histories
# --------------------------------------------------------------------------- #

def test_histories_follow_the_timestamp_not_the_file_order(splits):
    train, _, _ = splits

    histories = sequences.ordered_histories(train)

    assert histories["u1"] == ["i1", "i2", "i3", "i4"]
    assert histories["u2"] == ["j1", "j2", "j3"]


def test_an_empty_split_gives_an_empty_mapping():
    assert sequences.ordered_histories(frame([])) == {}


# --------------------------------------------------------------------------- #
# Comparability: one test list per user
# --------------------------------------------------------------------------- #

def test_test_has_exactly_one_row_per_user(splits):
    """The property the whole design rests on.

    u1 has two test interactions. If the test frame were expanded the way train
    is, u1 would produce two recommendation lists and Coverage would be counted
    over three lists instead of two. That number would not be comparable with
    BPR's, which is the only reason SASRec is in the study at all.
    """
    train, valid, test = splits

    built = sequences.build_sequences(train, valid, test, max_len=50)

    assert len(built["test"]) == 2
    assert sorted(built["test"][USER]) == ["u1", "u2"]


def test_every_user_with_test_interactions_gets_a_test_row(splits):
    train, valid, test = splits

    built = sequences.build_sequences(train, valid, test, max_len=50)

    assert set(built["test"][USER]) == set(test[USER])


def test_a_test_history_is_the_whole_pre_test_period(splits):
    """train then valid, in order, is what the general backbones also see."""
    train, valid, test = splits

    built = sequences.build_sequences(train, valid, test, max_len=50)
    histories = dict(zip(built["test"][USER], built["test"][SEQ]))

    assert histories["u1"] == ["i1", "i2", "i3", "i4", "i5"]
    assert histories["u2"] == ["j1", "j2", "j3", "j4"]


# --------------------------------------------------------------------------- #
# No leakage
# --------------------------------------------------------------------------- #

def test_no_test_item_appears_in_a_test_history(splits):
    train, valid, test = splits

    built = sequences.build_sequences(train, valid, test, max_len=50)

    test_items = set(test[ITEM])
    for _, history, _ in built["test"].itertuples(index=False):
        assert not set(history) & test_items


def test_a_train_row_never_reaches_outside_the_training_split(splits):
    train, valid, test = splits

    built = sequences.build_sequences(train, valid, test, max_len=50)

    for user, history, target in built["train"].itertuples(index=False):
        allowed = set(train.loc[train[USER] == user, ITEM])
        assert set(history) <= allowed
        assert target in allowed


def test_a_valid_history_stops_before_its_own_target(splits):
    """Validation is expanded, so row j must not contain target j."""
    train, valid, test = splits

    built = sequences.build_sequences(train, valid, test, max_len=50)

    for _, history, target in built["valid"].itertuples(index=False):
        assert target not in history


def test_train_is_expanded_one_row_per_next_item_decision(splits):
    """4 training items give 3 decisions, 3 give 2."""
    train, valid, test = splits

    built = sequences.build_sequences(train, valid, test, max_len=50)

    counts = built["train"][USER].value_counts().to_dict()
    assert counts == {"u1": 3, "u2": 2}


# --------------------------------------------------------------------------- #
# Truncation
# --------------------------------------------------------------------------- #

def test_histories_are_truncated_to_the_most_recent_max_len_items():
    """And it is the *recent* end that is kept, not the old one."""
    train = frame([("u1", f"i{n}", n) for n in range(1, 11)])
    valid = frame([("u1", "v1", 11)])
    test = frame([("u1", "t1", 12)])

    built = sequences.build_sequences(train, valid, test, max_len=3)

    for name in ("train", "valid", "test"):
        assert built[name][SEQ].map(len).max() <= 3
    # the pre-test history is i1..i10 then v1; the last three are i9, i10, v1
    assert built["test"][SEQ].iloc[0] == ["i9", "i10", "v1"]


# --------------------------------------------------------------------------- #
# validate
# --------------------------------------------------------------------------- #

def test_validate_passes_on_well_formed_tables(splits):
    train, valid, test = splits

    built = sequences.build_sequences(train, valid, test, max_len=50)

    assert sequences.validate(built, train, valid, test, max_len=50) == []


def test_validate_catches_a_test_frame_expanded_per_interaction(splits):
    """The exact mistake that would make the exposure metrics incomparable."""
    train, valid, test = splits
    built = sequences.build_sequences(train, valid, test, max_len=50)

    duplicated = pd.concat([built["test"], built["test"].iloc[[0]]], ignore_index=True)
    built["test"] = duplicated

    problems = sequences.validate(built, train, valid, test, max_len=50)

    assert any("one row per user" in problem for problem in problems)


def test_validate_catches_a_leaked_test_item(splits):
    train, valid, test = splits
    built = sequences.build_sequences(train, valid, test, max_len=50)

    built["test"].at[0, SEQ] = built["test"].at[0, SEQ] + ["i6"]

    problems = sequences.validate(built, train, valid, test, max_len=50)

    assert any("test item in their input history" in problem for problem in problems)


def test_validate_catches_a_dropped_user(splits):
    """A user silently missing from test would change the user set per backbone."""
    train, valid, test = splits
    built = sequences.build_sequences(train, valid, test, max_len=50)

    built["test"] = built["test"].iloc[1:].reset_index(drop=True)

    problems = sequences.validate(built, train, valid, test, max_len=50)

    assert any("no test" in problem for problem in problems)


def test_validate_catches_an_over_long_history(splits):
    train, valid, test = splits
    built = sequences.build_sequences(train, valid, test, max_len=50)

    problems = sequences.validate(built, train, valid, test, max_len=3)

    assert any("longer than max_len" in problem for problem in problems)


def test_validate_catches_an_empty_table(splits):
    train, valid, test = splits
    built = sequences.build_sequences(train, valid, test, max_len=50)

    built["valid"] = built["valid"].iloc[0:0]

    problems = sequences.validate(built, train, valid, test, max_len=50)

    assert any("came out empty" in problem for problem in problems)


def test_a_user_without_train_uses_valid_history_for_test():
    """A valid history can serve as test input without becoming training data."""
    train = frame([("u1", "i1", 10), ("u1", "i2", 20), ("u1", "i3", 30)])
    valid = frame([("u1", "i4", 40), ("u2", "j4", 45)])
    test = frame([("u1", "i5", 50), ("u2", "j5", 55)])

    built = sequences.build_sequences(train, valid, test, max_len=50)
    problems = sequences.validate(built, train, valid, test, max_len=50)

    assert problems == []

    # No training example is created from u2's validation interaction.
    assert "u2" not in set(built["train"][USER])

    # A single validation interaction has no preceding input history.
    assert "u2" not in set(built["valid"][USER])

    # Test input uses validation history; the test target stays separate.
    assert set(built["test"][USER]) == {"u1", "u2"}
    u2_test = built["test"].loc[built["test"][USER] == "u2"]
    assert len(u2_test) == 1
    assert u2_test.iloc[0][SEQ] == ["j4"]
    assert u2_test.iloc[0][ITEM] == "j5"


# --------------------------------------------------------------------------- #
# Atomic file format
# --------------------------------------------------------------------------- #

def test_the_atomic_file_header_declares_the_sequence_column(tmp_path):
    written = pd.DataFrame(
        [("u1", ["i1", "i2"], "i3")], columns=[USER, SEQ, ITEM]
    )
    path = tmp_path / "bench.train.inter"

    sequences.write_sequence_atomic(written, path)
    lines = path.read_text(encoding="utf-8").splitlines()

    assert lines[0] == "user_id:token\titem_id_list:token_seq\titem_id:token"
    # tabs between fields, spaces inside the list: that is RecBole's token_seq
    assert lines[1] == "u1\ti1 i2\ti3"


def test_item_length_is_not_written(tmp_path):
    """RecBole derives it from the list; supplying it too risks a type clash."""
    written = pd.DataFrame([("u1", ["i1"], "i2")], columns=[USER, SEQ, ITEM])
    path = tmp_path / "x.inter"

    sequences.write_sequence_atomic(written, path)

    assert "item_length" not in path.read_text(encoding="utf-8")


def test_build_sequence_dataset_dir_lays_out_the_three_benchmark_files(splits, tmp_path):
    train, valid, test = splits

    target, built = sequences.build_sequence_dataset_dir(
        train, valid, test, tmp_path, "bench", max_len=50
    )

    for split in ("train", "valid", "test"):
        assert (target / f"bench.{split}.inter").exists()
        assert split in built


def test_build_sequence_dataset_dir_refuses_users_without_any_history(tmp_path):
    """A test user with neither train nor valid history must still stop the run."""
    train = frame([("u1", "i1", 10), ("u1", "i2", 20)])
    valid = frame([("u1", "i3", 30)])
    test = frame([("u1", "i4", 40), ("u2", "j2", 45)])

    with pytest.raises(SystemExit) as caught:
        sequences.build_sequence_dataset_dir(
            train, valid, test, tmp_path, "bench", max_len=50
        )

    assert "no test sequence row" in str(caught.value)
    assert not (tmp_path / "bench").exists()


def _backbone_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_backbone", SRC / "run_backbone.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_sequential_backbone_refuses_a_randomly_split_dataset(tmp_path):
    """Random split plus sequential model is a question with no meaning.

    The test items come from anywhere in the user's timeline, so an input
    history can contain interactions that happened after the item being
    predicted. The model trains anyway and the results row looks ordinary.
    """
    import json

    (tmp_path / "meta.json").write_text(json.dumps({"split": "random"}), encoding="utf-8")
    backbone = _backbone_module()

    with pytest.raises(SystemExit) as caught:
        backbone.require_temporal_split(tmp_path, "SASRec")

    assert "split=random" in str(caught.value)


def test_a_temporal_split_is_allowed(tmp_path):
    import json

    (tmp_path / "meta.json").write_text(json.dumps({"split": "temporal"}), encoding="utf-8")
    backbone = _backbone_module()

    backbone.require_temporal_split(tmp_path, "SASRec")  # must not raise


def test_a_missing_meta_file_does_not_block_the_run(tmp_path):
    """A teammate's own data directory need not carry our meta.json."""
    backbone = _backbone_module()

    backbone.require_temporal_split(tmp_path, "SASRec")  # must not raise


def test_rebuilding_replaces_the_previous_dataset_dir(splits, tmp_path):
    """A stale file left from an earlier backbone would be read as this run's."""
    train, valid, test = splits
    target = tmp_path / "bench"
    target.mkdir()
    (target / "bench.train.inter").write_text("stale", encoding="utf-8")

    sequences.build_sequence_dataset_dir(
        train, valid, test, tmp_path, "bench", max_len=50
    )

    assert (target / "bench.train.inter").read_text(encoding="utf-8") != "stale"

def test_build_sequence_dataset_dir_writes_users_with_valid_only_history(tmp_path):
    train = frame([("u1", "i1", 10), ("u1", "i2", 20)])
    valid = frame([("u1", "i3", 30), ("u2", "j1", 35)])
    test = frame([("u1", "i4", 40), ("u2", "j2", 45)])

    target, built = sequences.build_sequence_dataset_dir(
        train, valid, test, tmp_path, "bench", max_len=50
    )

    assert set(built["test"][USER]) == {"u1", "u2"}

    for split in ("train", "valid", "test"):
        assert (target / f"bench.{split}.inter").exists()

    lines = (target / "bench.test.inter").read_text(
        encoding="utf-8"
    ).splitlines()
    assert "u2\tj1\tj2" in lines