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
                     "eval_batch_size", "stopping_step"):
            setattr(self, flag, given.get(flag))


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
    assert "grew" in str(caught.value)


def test_an_add_method_that_shrank_is_rejected(tmp_path):
    with pytest.raises(SystemExit) as caught:
        contract.write_outputs(
            _args(tmp_path), _frame(7), _frame(4), method="m", direction="add"
        )
    assert "shrank" in str(caught.value)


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
