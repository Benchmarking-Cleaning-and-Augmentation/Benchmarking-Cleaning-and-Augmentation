"""Turn the fixed splits into the sequence tables a sequential model needs.

A general recommender such as BPR or LightGCN consumes interactions as
independent pairs, so ``train.csv`` can be handed to RecBole almost as it
stands. A sequential model such as SASRec consumes them as ordered histories:
one training example is "given these items in this order, which comes next".
RecBole builds those sequences itself when it is allowed to split the data, but
this project does its own splitting and hands RecBole three fixed files, and
RecBole's ``SequentialDataset`` assumes a benchmark file already carries the
sequence columns. So this module builds them.

The one design decision worth knowing
-------------------------------------
Train and validation are expanded the usual way, one row per target position,
because that is how a sequential model learns.

**Test is not expanded.** It gets one row per user, whose input is everything
before the test period.

Without that, a user with sixteen test interactions would produce sixteen
recommendation lists, and Coverage and Gini would be counted over a hundred
thousand lists for SASRec against six thousand for BPR. The two numbers would
not mean the same thing and the backbones could not be compared.

With it, SASRec answers exactly the question the other backbones answer: given
everything before the test period, recommend K items. ``evaluate.py`` then
scores all three backbones with the same code and no special cases, checking
each list against the user's whole test set.

A note on the target column
---------------------------
The ``item_id`` of a test row is the user's *first* test interaction, not all of
them, because a RecBole atomic row holds one target. Nothing in this study is
scored from it: it feeds only RecBole's own internal metric, which is ignored.
The ground truth that counts is read from ``test.csv`` by ``evaluate.py``, and
it is the user's whole test set, identical to what BPR and LightGCN are scored
against.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

USER = "user_id"
ITEM = "item_id"
TIME = "timestamp"
SEQ = "item_id_list"


def ordered_histories(frame: pd.DataFrame) -> dict[str, list]:
    """Each user's items in timestamp order, as the fixed split defines them."""
    if len(frame) == 0:
        return {}
    ordered = frame.sort_values([USER, TIME], kind="mergesort")
    return {user: group[ITEM].tolist() for user, group in ordered.groupby(USER, sort=False)}


def build_sequences(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    max_len: int = 50,
) -> dict[str, pd.DataFrame]:
    """Build the train / valid / test sequence tables.

    Each returned frame has the columns ``user_id``, ``item_id_list`` and
    ``item_id``, where the list is the input history and ``item_id`` is the
    target. Histories are truncated to the most recent ``max_len`` items, which
    is what SASRec's positional embedding is sized for.
    """
    h_train = ordered_histories(train)
    h_valid = ordered_histories(valid)
    h_test = ordered_histories(test)

    rows: dict[str, list] = {"train": [], "valid": [], "test": []}

    ### Include users whose train history was removed but valid history remains.
    users = dict.fromkeys([*h_train, *h_valid])

    for user in users:
        tr = h_train.get(user, [])

    ### training: every next-item decision inside the training split
        for position in range(1, len(tr)):
            rows["train"].append((user, tr[max(0, position - max_len):position], tr[position]))

        va = h_valid.get(user, [])
        for position, target in enumerate(va):
            history = (tr + va[:position])[-max_len:]
            if history:
                rows["valid"].append((user, history, target))

        # test: one row per user, input is everything before the test period
        if h_test.get(user):
            history = (tr + va)[-max_len:]
            if history:
                rows["test"].append((user, history, h_test[user][0]))

    return {
        name: pd.DataFrame(data, columns=[USER, SEQ, ITEM])
        for name, data in rows.items()
    }


def validate(
    sequences: dict[str, pd.DataFrame],
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    max_len: int,
) -> list[str]:
    """Check the sequence tables before anything is trained on them.

    These are the properties that make the comparison valid. Catching a breach
    here costs a second; catching it from a strange results table costs a day.
    """
    problems = []
    h_train = ordered_histories(train)
    h_valid = ordered_histories(valid)
    h_test = ordered_histories(test)

    test_frame = sequences["test"]
    if len(test_frame) != test_frame[USER].nunique():
        problems.append(
            f"test has {len(test_frame)} rows for {test_frame[USER].nunique()} "
            f"users; it must be exactly one row per user or the exposure "
            f"metrics stop being comparable with the other backbones"
        )

    leaked = sum(
        1
        for user, history, _ in test_frame.itertuples(index=False)
        if set(history) & set(h_test.get(user, []))
    )
    if leaked:
        problems.append(f"{leaked} test row(s) contain a test item in their input history")

    for name, allowed in (("train", h_train), ("valid", None)):
        frame = sequences[name]
        for user, history, target in frame.itertuples(index=False):
            if name == "train":
                permitted = set(h_train.get(user, []))
            else:
                permitted = set(h_train.get(user, [])) | set(h_valid.get(user, []))
            if not set(history) <= permitted or target not in permitted:
                problems.append(f"a {name} row for user {user} uses items from outside its split")
                break

    too_long = [
        name
        for name, frame in sequences.items()
        if len(frame) and frame[SEQ].map(len).max() > max_len
    ]
    if too_long:
        problems.append(f"{too_long} contain histories longer than max_len={max_len}")

    empty = [name for name, frame in sequences.items() if frame.empty]
    if empty:
        problems.append(f"{empty} came out empty; check that the splits are not tiny")

    missing_users = set(h_test) - set(test_frame[USER])
    if missing_users:
        problems.append(
            f"{len(missing_users)} user(s) have test interactions but no test "
            f"sequence row, so they would be silently dropped from scoring"
        )

    return problems


def write_sequence_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Write one RecBole sequential .inter file.

    ``token_seq`` is RecBole's type for a space separated list of tokens inside
    an otherwise tab separated file. ``item_length`` is deliberately not
    written: RecBole computes it from the list when it loads a benchmark file,
    and supplying it as well risks a type conflict.
    """
    header = "\t".join([f"{USER}:token", f"{SEQ}:token_seq", f"{ITEM}:token"])
    with path.open("w", encoding="utf-8") as handle:
        handle.write(header + "\n")
        for user, history, target in frame.itertuples(index=False):
            handle.write(f"{user}\t{' '.join(map(str, history))}\t{target}\n")


def build_sequence_dataset_dir(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    root: Path,
    name: str,
    max_len: int = 50,
) -> tuple[Path, dict[str, pd.DataFrame]]:
    """Lay out the three sequential benchmark files and return them for logging."""
    sequences = build_sequences(train, valid, test, max_len=max_len)

    problems = validate(sequences, train, valid, test, max_len)
    if problems:
        raise SystemExit(
            "the sequence tables are not usable:\n  "
            + "\n  ".join(problems)
        )

    target = root / name
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for split, frame in sequences.items():
        write_sequence_atomic(frame, target / f"{name}.{split}.inter")
    return target, sequences
