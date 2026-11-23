"""Tests for the file contract between the pipeline stages.

The stages only ever meet through two files, so a misspelled manifest key does
not raise anywhere. It produces a results table with a silently empty column,
which is the kind of defect that survives until someone tries to analyse the
column months later. These tests check the joins rather than the behaviour.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "interventions"))

import contract  # noqa: E402
import evaluate  # noqa: E402


def _manifest_keys_written_by(path: Path) -> set[str]:
    """Every string literal used as a manifest key in a source file."""
    import re

    text = path.read_text(encoding="utf-8")
    return set(re.findall(r'"([a-z_0-9]+)":', text))


def test_every_results_column_is_actually_written_somewhere():
    """Catches a manifest key that evaluate.py reads but nobody writes.

    This is how `epochs_trained` slipped in: run_backbone.py wrote
    `epochs_configured`, evaluate.py asked for `epochs_trained`, and the results
    table gained a column that was empty in every row without anything failing.
    """
    written = _manifest_keys_written_by(SRC / "interventions" / "contract.py")
    written |= _manifest_keys_written_by(SRC / "run_backbone.py")
    # evaluate.py supplies this one itself when the manifest does not.
    written.add("run_name")

    missing = [c for c in evaluate.MANIFEST_COLUMNS if c not in written]
    assert not missing, (
        f"evaluate.py reads manifest key(s) {missing} that neither "
        f"contract.py nor run_backbone.py writes, so those columns would be "
        f"empty in every row of results.csv"
    )


def _run_intervention(cmd: list[str], tmp_path: Path) -> dict:
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def prepared(tmp_path_factory) -> Path:
    """A small prepared dataset, built by the real prepare_data.py."""
    sys.path.insert(0, str(ROOT / "tests"))
    from smoke_pipeline import generate_raw

    base = tmp_path_factory.mktemp("prepared")
    raw = base / "ratings.dat"
    generate_raw(raw)
    out = base / "data"
    subprocess.run(
        [sys.executable, str(SRC / "prepare_data.py"), "--raw", str(raw), "--out", str(out)],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    return out


def test_controls_and_template_agree_on_manifest_keys(prepared, tmp_path):
    """A teammate's method must produce the same manifest shape as a control."""
    control_dir = tmp_path / "control"
    template_dir = tmp_path / "template"

    control = _run_intervention(
        [sys.executable, str(SRC / "intervene.py"), "--data", str(prepared),
         "--method", "random_drop", "--out", str(control_dir),
         "--budget_frac", "0.05", "--seed", "1"],
        control_dir,
    )
    template = _run_intervention(
        [sys.executable, str(SRC / "interventions" / "_template.py"), "--data", str(prepared),
         "--out", str(template_dir), "--budget_frac", "0.05", "--seed", "1"],
        template_dir,
    )

    required = {
        "method", "direction", "budget_requested", "n_edits_actual",
        "n_train_before", "n_train_after", "seed", "data_dir",
    }
    assert required <= set(control), f"control is missing {required - set(control)}"
    assert required <= set(template), f"template is missing {required - set(template)}"
    # The template may add its own extra keys; the required shape must match.
    assert set(control) <= set(template) or required <= set(control) & set(template)


def test_budget_is_honoured_by_a_control(prepared, tmp_path):
    out = tmp_path / "drop"
    manifest = _run_intervention(
        [sys.executable, str(SRC / "intervene.py"), "--data", str(prepared),
         "--method", "random_drop", "--out", str(out),
         "--budget", "100", "--seed", "1"],
        out,
    )
    assert manifest["budget_requested"] == 100
    assert manifest["n_edits_actual"] == 100
    assert manifest["n_train_after"] == manifest["n_train_before"] - 100


def test_edited_file_has_exactly_the_contract_columns(prepared, tmp_path):
    out = tmp_path / "base"
    _run_intervention(
        [sys.executable, str(SRC / "intervene.py"), "--data", str(prepared),
         "--method", "baseline", "--out", str(out), "--seed", "1"],
        out,
    )
    frame = pd.read_csv(out / "train_edited.csv")
    assert list(frame.columns) == contract.COLUMNS


def test_write_outputs_rejects_an_unknown_direction(tmp_path):
    args = type("Args", (), {"out": str(tmp_path), "data": str(tmp_path),
                             "budget": None, "budget_frac": None, "seed": 1})()
    frame = pd.DataFrame({c: [1] for c in contract.COLUMNS})
    with pytest.raises(SystemExit) as caught:
        contract.write_outputs(args, frame, frame, method="m", direction="sideways")
    assert "direction" in str(caught.value)


def test_write_outputs_rejects_a_missing_column(tmp_path):
    args = type("Args", (), {"out": str(tmp_path), "data": str(tmp_path),
                             "budget": None, "budget_frac": None, "seed": 1})()
    full = pd.DataFrame({c: [1] for c in contract.COLUMNS})
    broken = full.drop(columns=[contract.TIME])
    with pytest.raises(SystemExit) as caught:
        contract.write_outputs(args, full, broken, method="m", direction="remove")
    assert contract.TIME in str(caught.value)


def test_direction_both_counts_edits_as_a_symmetric_difference(tmp_path):
    """A hybrid method removes and adds, so neither row count alone is the budget."""
    args = type("Args", (), {"out": str(tmp_path), "data": str(tmp_path),
                             "budget": 4, "budget_frac": None, "seed": 1})()
    before = pd.DataFrame({
        contract.USER: ["u1", "u1", "u2", "u2"],
        contract.ITEM: ["a", "b", "c", "d"],
        contract.RATING: [1.0] * 4,
        contract.TIME: [1, 2, 3, 4],
    })
    # drop two pairs, add two different ones: the row count is unchanged
    after = pd.DataFrame({
        contract.USER: ["u1", "u1", "u2", "u2"],
        contract.ITEM: ["a", "z", "c", "y"],
        contract.RATING: [1.0] * 4,
        contract.TIME: [1, 2, 3, 4],
    })

    manifest = contract.write_outputs(args, before, after, method="hybrid", direction="both")

    assert manifest["n_train_before"] == manifest["n_train_after"] == 4
    assert manifest["n_edits_actual"] == 4, "two removed plus two added"


def test_extra_keys_reach_the_manifest(tmp_path):
    args = type("Args", (), {"out": str(tmp_path), "data": str(tmp_path),
                             "budget": None, "budget_frac": None, "seed": 1})()
    frame = pd.DataFrame({c: [1] for c in contract.COLUMNS})

    manifest = contract.write_outputs(
        args, frame, frame, method="m", direction="none",
        extra={"llm_model": "gpt-4o-mini", "n_api_calls": 12},
    )

    assert manifest["llm_model"] == "gpt-4o-mini"
    assert manifest["n_api_calls"] == 12
    on_disk = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["llm_model"] == "gpt-4o-mini"


def test_builtin_method_lists_agree():
    """run_grid.py must know about exactly the controls intervene.py implements."""
    sys.path.insert(0, str(ROOT))
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_grid", ROOT / "run_grid.py")
    run_grid = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_grid)

    spec2 = importlib.util.spec_from_file_location("intervene", SRC / "intervene.py")
    intervene = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(intervene)

    assert set(run_grid.BUILTIN_METHODS) == set(intervene.METHODS), (
        "run_grid.py would either reject a control that exists or route a "
        "control to a file that does not"
    )


def test_metric_names_in_results_match_the_metrics_module():
    """Every metric evaluate.py can emit is produced by metrics.py itself."""
    import metrics

    row = metrics.evaluate_run(
        topk={"u1": ["a", "b"]},
        truth={"u1": {"a"}},
        popularity={"a": 5, "b": 1},
        universe=["a", "b", "c"],
        tail={"c"},
        ks=(2,),
    )
    for name in ("recall@2", "ndcg@2", "arp@2", "gini@2", "coverage@2",
                 "tail_recall@2", "tail_recall_support@2", "aplt@2"):
        assert name in row, f"metrics.evaluate_run no longer emits {name}"
    assert np.isfinite(row["recall@2"])


# --------------------------------------------------------------------------- #
# Backbone configuration precedence
# --------------------------------------------------------------------------- #

def _backbone_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_backbone", SRC / "run_backbone.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Args:
    """Stand-in for parsed arguments; None means the flag was not given."""

    def __init__(self, **given):
        for flag in ("epochs", "lr", "embedding_size", "train_batch_size",
                     "eval_batch_size", "stopping_step", "max_len"):
            setattr(self, flag, given.get(flag))
        self.backbone = given.get("backbone", "BPR")
        self.seed = given.get("seed", 1)
        self.run = given.get("run", "runs/x")
        self.device = given.get("device", "cpu")


def test_the_backbone_yaml_is_not_silently_overridden():
    """RecBole ranks config_dict above the yaml, so our defaults must stay out.

    Passing every default into config_dict would make editing config/*.yaml do
    nothing at all: a run would quietly train at embedding_size 64 while the
    yaml said 128, and the configuration recorded in the paper would be wrong.
    """
    backbone = _backbone_module()
    yaml_keys = {"embedding_size", "learning_rate", "epochs"}

    resolved = backbone.resolve_tunables(_Args(), yaml_keys)

    for key in yaml_keys:
        assert key not in resolved, (
            f"{key} is set by the yaml, so putting it in config_dict would "
            f"override the yaml"
        )
    # knobs the yaml says nothing about still get our documented default
    assert resolved["train_batch_size"] == backbone.TUNABLE_DEFAULTS["train_batch_size"]
    assert resolved["stopping_step"] == backbone.TUNABLE_DEFAULTS["stopping_step"]


def test_an_explicit_flag_beats_the_yaml():
    backbone = _backbone_module()

    resolved = backbone.resolve_tunables(
        _Args(embedding_size=128), yaml_keys={"embedding_size"}
    )

    assert resolved["embedding_size"] == 128


def test_defaults_apply_when_there_is_no_yaml():
    backbone = _backbone_module()

    resolved = backbone.resolve_tunables(_Args(), yaml_keys=set())

    assert resolved == backbone.TUNABLE_DEFAULTS


def test_shipped_backbone_yamls_parse_and_define_the_frozen_knobs():
    """config/*.yaml is what freezes the model side; it must actually define it."""
    backbone = _backbone_module()
    for name in ("bpr", "lightgcn"):
        keys = backbone.read_yaml_keys(str(ROOT / "config" / f"{name}.yaml"))
        assert keys, f"config/{name}.yaml did not parse into settings"
        for required in ("embedding_size", "learning_rate", "epochs", "stopping_step"):
            assert required in keys, f"config/{name}.yaml does not pin {required}"


def test_a_sequential_config_declares_the_shared_item_id_space():
    """The silent one.

    RecBole gives each token column its own internal id space unless told that
    two columns share one. Our history column is read from a file as raw
    tokens, so without ``alias_of_item_id`` the token "73" becomes internal id
    1 in item_id and 2 in item_id_list, and the model trains on histories
    pointing at the wrong items. Verified against RecBole 1.2.1: the two
    vocabularies come back in different orders and nothing raises.
    """
    backbone = _backbone_module()

    config = backbone.build_config_dict(
        _Args(backbone="SASRec"), ROOT / "x", "bench", yaml_keys=set(), max_len=50
    )

    assert config["alias_of_item_id"] == [backbone.SEQ]


def test_a_sequential_config_leaves_the_loss_to_the_yaml():
    """loss_type and its negative sampling belong together, and the yaml owns both.

    Setting them here would override config/sasrec.yaml, because RecBole ranks
    config_dict higher: switching the yaml to a BPR loss would appear to do
    nothing while the run stayed on a full softmax.
    """
    backbone = _backbone_module()

    config = backbone.build_config_dict(
        _Args(backbone="SASRec"), ROOT / "x", "bench", yaml_keys=set(), max_len=50
    )

    assert "loss_type" not in config
    assert "train_neg_sample_args" not in config


def test_a_general_config_declares_no_sequence_fields():
    backbone = _backbone_module()

    config = backbone.build_config_dict(
        _Args(backbone="BPR"), ROOT / "x", "bench", yaml_keys=set()
    )

    for key in ("alias_of_item_id", "MAX_ITEM_LIST_LENGTH", "LIST_SUFFIX"):
        assert key not in config
    assert config["load_col"]["inter"] == ["user_id", "item_id", "rating", "timestamp"]


def test_the_history_length_comes_from_the_yaml_when_the_flag_is_absent():
    """The atomic files and the positional embedding must use the same number.

    They are built in two different places from this one value, so if the yaml
    said 200 and the files were truncated at the hardcoded 50, every history
    would be silently padded out to 200.
    """
    backbone = _backbone_module()

    assert backbone.resolve_max_len(_Args(), {"MAX_ITEM_LIST_LENGTH": 200}) == 200
    assert backbone.resolve_max_len(_Args(max_len=30), {"MAX_ITEM_LIST_LENGTH": 200}) == 30
    assert backbone.resolve_max_len(_Args(), {}) == backbone.MAX_LEN_DEFAULT


def test_the_shipped_sasrec_yaml_pins_the_sequence_settings():
    backbone = _backbone_module()

    values = backbone.read_yaml(str(ROOT / "config" / "sasrec.yaml"))

    assert values["MAX_ITEM_LIST_LENGTH"] > 0
    assert values["loss_type"] == "CE"
    # RecBole rejects a CE loss alongside negative sampling, so the two have to
    # agree in the file that owns them
    assert values["train_neg_sample_args"] is None


def test_every_supported_backbone_has_a_config():
    backbone = _backbone_module()
    for name in backbone.SUPPORTED:
        path = ROOT / "config" / f"{name.lower()}.yaml"
        assert path.exists(), (
            f"{name} is offered on the command line but has no {path.name}, so "
            f"it would train on RecBole's defaults while every other condition "
            f"uses pinned ones"
        )


# --------------------------------------------------------------------------- #
# write_outputs guards against methods that misreport themselves
# --------------------------------------------------------------------------- #

def _args(tmp_path, **over):
    base = {"out": str(tmp_path), "data": str(tmp_path),
            "budget": None, "budget_frac": None, "seed": 1}
    base.update(over)
    return type("Args", (), base)()


def _frame(n):
    return pd.DataFrame({
        contract.USER: [f"u{i}" for i in range(n)],
        contract.ITEM: [f"i{i}" for i in range(n)],
        contract.RATING: [1.0] * n,
        contract.TIME: list(range(n)),
    })


def test_fabricated_interactions_land_inside_the_users_own_training_period():
    """random_add must not pile its noise at the end of every history.

    The timestamp is inert for BPR and LightGCN, so this was free to be
    arbitrary until SASRec arrived. For a sequential model the end of a history
    is both the most heavily weighted position and the part that survives
    truncation, so stamping every fake interaction after the last real one would
    turn the control into "noise in the highest leverage slot" -- a different
    claim from "random addition".
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("intervene", SRC / "intervene.py")
    intervene = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(intervene)

    train = pd.DataFrame({
        contract.USER: ["u1"] * 4 + ["u2"] * 4,
        contract.ITEM: [f"i{n}" for n in range(4)] + [f"j{n}" for n in range(4)],
        contract.RATING: [4.0] * 8,
        # two users on completely different, non-overlapping time ranges
        contract.TIME: [10, 20, 30, 40] + [1000, 1010, 1020, 1030],
    })
    universe = np.array([f"i{n}" for n in range(20)] + [f"j{n}" for n in range(20)])

    edited = intervene.random_add(train, 12, universe, np.random.default_rng(0))

    observed = set(map(tuple, train[[contract.USER, contract.ITEM]].to_numpy()))
    added = edited[
        [
            (user, item) not in observed
            for user, item in zip(edited[contract.USER], edited[contract.ITEM])
        ]
    ]
    assert len(added) > 0

    spans = train.groupby(contract.USER)[contract.TIME].agg(["min", "max"])
    for user, time in zip(added[contract.USER], added[contract.TIME]):
        low, high = spans.loc[user, "min"], spans.loc[user, "max"]
        assert low <= time <= high, (
            f"a fabricated interaction for {user} is stamped at {time}, outside "
            f"that user's training period [{low}, {high}]"
        )

    # and specifically not all at one instant, which is the failure being guarded
    assert added[contract.TIME].nunique() > 1


def _data_dir_with_heldout(tmp_path, valid_rows, test_rows):
    """Write the valid.csv / test.csv an intervention's --data points at."""
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    for name, rows in (("valid", valid_rows), ("test", test_rows)):
        pd.DataFrame(rows, columns=[contract.USER, contract.ITEM,
                                    contract.RATING, contract.TIME]).to_csv(
            data / f"{name}.csv", index=False
        )
    return data


def test_an_augmentation_that_fabricates_a_held_out_pair_is_rejected(tmp_path):
    """The most expensive mistake in the pipeline, and invisible from both sides.

    A candidate sampled as "not observed in train" may well be observed in
    valid or test. Fabricating it puts the answer into the training data. For a
    sequential model it lands in the input history. For BPR and LightGCN it is
    worse in the other direction: RecBole masks a user's training history out
    of their recommendations, so the held out item becomes unrecommendable and
    the user cannot score a hit on it at all, which penalises the method for
    something it did not do.
    """
    data = _data_dir_with_heldout(
        tmp_path,
        valid_rows=[("u0", "held_valid", 4.0, 100)],
        test_rows=[("u1", "held_test", 4.0, 200)],
    )
    before = _frame(3)
    after = pd.concat([
        before,
        pd.DataFrame([("u1", "held_test", 4.0, 50)], columns=before.columns),
    ], ignore_index=True)

    args = _args(tmp_path)
    args.data = str(data)

    with pytest.raises(SystemExit) as caught:
        contract.write_outputs(args, before, after, method="aug", direction="add")

    message = str(caught.value)
    assert "held out in valid or test" in message
    assert "heldout_pairs" in message, "the error must say how to fix it"


def test_a_fabricated_validation_pair_is_rejected_too(tmp_path):
    data = _data_dir_with_heldout(
        tmp_path,
        valid_rows=[("u0", "held_valid", 4.0, 100)],
        test_rows=[("u1", "held_test", 4.0, 200)],
    )
    before = _frame(3)
    after = pd.concat([
        before,
        pd.DataFrame([("u0", "held_valid", 4.0, 50)], columns=before.columns),
    ], ignore_index=True)

    args = _args(tmp_path)
    args.data = str(data)

    with pytest.raises(SystemExit):
        contract.write_outputs(args, before, after, method="aug", direction="add")


def test_a_clean_augmentation_passes(tmp_path):
    data = _data_dir_with_heldout(
        tmp_path,
        valid_rows=[("u0", "held_valid", 4.0, 100)],
        test_rows=[("u1", "held_test", 4.0, 200)],
    )
    before = _frame(3)
    after = pd.concat([
        before,
        pd.DataFrame([("u0", "never_seen", 4.0, 50)], columns=before.columns),
    ], ignore_index=True)

    args = _args(tmp_path)
    args.data = str(data)

    manifest = contract.write_outputs(args, before, after, method="aug", direction="add")

    assert manifest["n_edits_actual"] == 1


def test_a_removal_method_is_not_charged_for_the_held_out_check(tmp_path):
    """Removing interactions cannot introduce a leak, so the check is skipped."""
    data = _data_dir_with_heldout(
        tmp_path,
        valid_rows=[("u0", "held_valid", 4.0, 100)],
        test_rows=[("u1", "held_test", 4.0, 200)],
    )
    args = _args(tmp_path)
    args.data = str(data)

    manifest = contract.write_outputs(
        args, _frame(5), _frame(3), method="clean", direction="remove"
    )

    assert manifest["n_edits_actual"] == 2


def test_random_add_never_fabricates_a_held_out_pair():
    """The control arm that had this bug, pinned down.

    'Unobserved' measured against the training split alone includes every held
    out interaction. On ML-1M roughly 0.5 percent of the 39,986 fabricated
    pairs would land on a test interaction.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("intervene", SRC / "intervene.py")
    intervene = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(intervene)

    # Deliberately dense: 4 users x 6 items, with half of the grid held out, so
    # a sampler that ignores heldout is almost certain to hit one.
    train = pd.DataFrame({
        contract.USER: ["u1", "u1", "u2", "u2", "u3", "u3", "u4", "u4"],
        contract.ITEM: ["i1", "i2", "i1", "i2", "i1", "i3", "i2", "i3"],
        contract.RATING: [4.0] * 8,
        contract.TIME: list(range(8)),
    })
    universe = np.array([f"i{n}" for n in range(1, 7)])
    heldout = {
        (user, item)
        for user in ("u1", "u2", "u3", "u4")
        for item in ("i4", "i5")
    }

    edited = intervene.random_add(
        train, 8, universe, np.random.default_rng(1), heldout=heldout
    )

    introduced = set(
        map(tuple, edited[[contract.USER, contract.ITEM]].to_numpy())
    ) - set(map(tuple, train[[contract.USER, contract.ITEM]].to_numpy()))
    assert introduced, "the control must actually add something"
    assert not (introduced & heldout)


def test_heldout_pairs_reads_both_split_files(tmp_path):
    data = _data_dir_with_heldout(
        tmp_path,
        valid_rows=[("u0", "a", 4.0, 1)],
        test_rows=[("u1", "b", 4.0, 2)],
    )

    pairs = contract.heldout_pairs(data)

    assert pairs == {("u0", "a"), ("u1", "b")}


def test_heldout_pairs_is_empty_when_the_files_are_absent(tmp_path):
    """A teammate's own data directory need not look like ours."""
    assert contract.heldout_pairs(tmp_path) == set()


def test_extra_may_not_overwrite_the_accounting(tmp_path):
    """A method reporting its own n_edits_actual would break matched budgets."""
    with pytest.raises(SystemExit) as caught:
        contract.write_outputs(
            _args(tmp_path), _frame(4), _frame(4), method="m", direction="none",
            extra={"n_edits_actual": 99999},
        )
    assert "n_edits_actual" in str(caught.value)


def test_a_remove_method_that_grew_is_rejected(tmp_path):
    with pytest.raises(SystemExit) as caught:
        contract.write_outputs(
            _args(tmp_path), _frame(4), _frame(7), method="m", direction="remove"
        )
    assert "were added" in str(caught.value)


def test_an_add_method_that_shrank_is_rejected(tmp_path):
    with pytest.raises(SystemExit) as caught:
        contract.write_outputs(
            _args(tmp_path), _frame(7), _frame(4), method="m", direction="add"
        )
    assert "were removed" in str(caught.value)


def test_a_swap_is_not_mistaken_for_a_no_op(tmp_path):
    """The failure a row count cannot see.

    A method that removes two interactions and adds two others has exactly the
    length it started with. Counted by length, that is zero edits, so the most
    aggressive condition in a grid would be recorded as having changed nothing
    and would still be compared against the others as if the budget had been
    matched.
    """
    before = _frame(4)
    after = before.copy()
    after.loc[0, contract.ITEM] = "brand_new_a"
    after.loc[1, contract.ITEM] = "brand_new_b"

    with pytest.raises(SystemExit) as caught:
        contract.write_outputs(
            _args(tmp_path), before, after, method="m", direction="remove"
        )
    assert "2 interaction(s) were added" in str(caught.value)

    manifest = contract.write_outputs(
        _args(tmp_path), before, after, method="m", direction="both"
    )
    assert manifest["n_edits_actual"] == 4, "two removed plus two added"


def test_duplicated_pairs_each_count_as_an_edit(tmp_path):
    """repeat_add's whole point: the same pair written twice is two interactions."""
    before = _frame(3)
    after = pd.concat([before, before.iloc[[0, 1]]], ignore_index=True)

    manifest = contract.write_outputs(
        _args(tmp_path), before, after, method="repeat_like", direction="add"
    )

    assert manifest["n_edits_actual"] == 2


def test_a_no_op_condition_must_be_byte_identical(tmp_path):
    """The baseline is what every other condition is measured against."""
    before = _frame(4)
    after = before.copy()
    after.loc[0, contract.ITEM] = "something_else"

    with pytest.raises(SystemExit) as caught:
        contract.write_outputs(
            _args(tmp_path), before, after, method="baseline", direction="none"
        )
    assert "identical" in str(caught.value)


def test_a_genuine_no_op_passes(tmp_path):
    before = _frame(4)
    manifest = contract.write_outputs(
        _args(tmp_path), before, before.copy(), method="baseline", direction="none"
    )
    assert manifest["n_edits_actual"] == 0
