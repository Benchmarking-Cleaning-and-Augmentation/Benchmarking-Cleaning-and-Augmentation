"""Standalone method checks; shared pipeline tests are kept unchanged."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/interventions"))
from uniform_augmentation import apply


def inputs():
    train = pd.DataFrame([
        ("u1", "01", 4.0, 10), ("u1", "02", 2.0, 20),
        ("u2", "02", 5.0, 30), ("u2", "03", 3.0, 40),
    ], columns=["user_id", "item_id", "rating", "timestamp"])
    stats = pd.DataFrame({"item_id": ["01", "02", "03", "04", "05"]})
    return train, stats


def test_additions_preserve_training_and_exclude_heldout():
    train, stats = inputs()
    heldout = {("u1", "03"), ("u2", "01")}
    out = apply(train, stats, 4, np.random.default_rng(1), heldout=heldout)
    pd.testing.assert_frame_equal(out.iloc[:len(train)], train)
    assert len(out) == len(train) + 4
    assert not out.duplicated(["user_id", "item_id"]).any()
    assert not (set(map(tuple, out[["user_id", "item_id"]].to_numpy())) & heldout)
    extra = out.iloc[len(train):]
    spans = train.groupby("user_id").timestamp.agg(["min", "max"])
    for row in extra.itertuples():
        assert spans.loc[row.user_id, "min"] <= row.timestamp <= spans.loc[row.user_id, "max"]
        assert row.rating == train.rating.median()


def test_seed_reproducibility_and_no_input_mutation():
    train, stats = inputs()
    original = train.copy(deep=True)
    one = apply(train, stats, 3, np.random.default_rng(7), heldout=set())
    two = apply(train, stats, 3, np.random.default_rng(7), heldout=set())
    pd.testing.assert_frame_equal(one, two)
    pd.testing.assert_frame_equal(train, original)


def test_zero_budget_and_invalid_budgets():
    train, stats = inputs()
    pd.testing.assert_frame_equal(apply(train, stats, 0, np.random.default_rng(0), heldout=set()), train)
    with pytest.raises(ValueError, match="nonnegative"):
        apply(train, stats, -1, np.random.default_rng(0), heldout=set())
    with pytest.raises(ValueError, match="no partial output"):
        apply(train, stats, 7, np.random.default_rng(0), heldout=set())
