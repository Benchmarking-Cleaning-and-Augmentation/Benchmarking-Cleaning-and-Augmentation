"""Train one backbone on one edited training split and export its top-K lists.

RecBole is used for training only. Evaluation is deliberately not delegated to
it: the study needs popularity bias metrics measured against a yardstick fixed
before the intervention, and it needs every condition scored by the same code.
So this script stops as soon as the model has produced ranked lists, writes them
out as original dataset ids, and leaves scoring to evaluate.py.

Two details matter for the comparison to be valid.

First, the splits are not re-derived. RecBole is given the train / validation /
test files from prepare_data.py through ``benchmark_filename``, so the test set
is byte for byte the same in every condition.

Second, the lists are exported as the dataset's own user and item ids, not
RecBole's internal integer ids. Internal ids shift whenever the set of tokens
changes, which happens as soon as a cleaning method removes the last
interaction of some item. Exporting original ids makes the output stable across
conditions.

Usage
-----
    python src/run_backbone.py --data data/ml1m --run runs/baseline_seed1 \
        --backbone BPR --seed 1 --topk 50

    python src/run_backbone.py --data data/ml1m --run runs/baseline_seed1 \
        --backbone LightGCN --seed 1 --topk 50 --config config/lightgcn.yaml

The run directory must already contain train_edited.csv and manifest.json from
intervene.py, or from a teammate's pipeline that follows the same contract. The
script writes topk.csv into the same directory and extends manifest.json with
the backbone, the number of epochs trained and the best validation score.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

# Must come before any RecBole import: RecBole 1.2.1 calls NumPy and SciPy names
# that both libraries have since removed. See _compat.py for why pinning them
# back down is not an option.
import _compat

USER = "user_id"
ITEM = "item_id"
TIME = "timestamp"
RATING = "rating"

# Item and user ids are tokens, not numbers. Reading them as strings keeps
# leading zeros (Amazon ASINs such as 0205616461 have them) and guarantees
# that every file in the pipeline agrees on how an id compares.
ID_DTYPE = {"user_id": str, "item_id": str}

# The two backbones the study commits to, both verified end to end on
# MovieLens-1M. Each has a frozen configuration under config/, which is what
# makes "only the data edit changed" true.
#
# Adding another general recommender means adding its yaml alongside and
# recording a baseline for it; without the yaml it would silently train on
# RecBole's defaults while every other condition uses pinned ones.
#
# A sequential model such as SASRec cannot be added by listing it here at all.
# It needs the data as per user sequences rather than as independent pairs,
# which changes the atomic files, the split convention, and what a single top-K
# list even means.
#
# ItemKNN and the other TRADITIONAL models are out for a different reason: they
# have no learning rate and no negative sampling, so the training configuration
# below does not apply to them.
SUPPORTED = {
    "BPR": "general_recommender",
    "LightGCN": "general_recommender",
}


# --------------------------------------------------------------------------- #
# Atomic files
# --------------------------------------------------------------------------- #

def write_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Write one RecBole .inter atomic file.

    RecBole identifies a column's type from a suffix in the header, so the
    header is written by hand rather than by pandas. Ids are written as tokens
    (strings) to stop RecBole from treating them as continuous features.
    """
    out = frame[[USER, ITEM, RATING, TIME]].copy()
    header = "\t".join(
        [f"{USER}:token", f"{ITEM}:token", f"{RATING}:float", f"{TIME}:float"]
    )
    with path.open("w", encoding="utf-8") as handle:
        handle.write(header + "\n")
        out.to_csv(handle, sep="\t", header=False, index=False, lineterminator="\n")


def build_dataset_dir(
    train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame, root: Path, name: str
) -> Path:
    """Lay out the three benchmark atomic files RecBole expects."""
    target = root / name
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    write_atomic(train, target / f"{name}.train.inter")
    write_atomic(valid, target / f"{name}.valid.inter")
    write_atomic(test, target / f"{name}.test.inter")
    return target


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

# Training knobs that a backbone yaml may also set. RecBole gives config_dict a
# higher priority than config_file_list, so passing one of these unconditionally
# would silently override the yaml: editing embedding_size in config/*.yaml
# would appear to do nothing. They are therefore only injected when the yaml
# does not define them, or when the command line names them explicitly.
TUNABLE_DEFAULTS = {
    "epochs": 300,
    "learning_rate": 0.001,
    "embedding_size": 64,
    "train_batch_size": 2048,
    "eval_batch_size": 4096,
    "stopping_step": 10,
}

# command line flag -> RecBole config key
_FLAG_TO_KEY = {
    "epochs": "epochs",
    "lr": "learning_rate",
    "embedding_size": "embedding_size",
    "train_batch_size": "train_batch_size",
    "eval_batch_size": "eval_batch_size",
    "stopping_step": "stopping_step",
}


def read_yaml_keys(path: str | None) -> set[str]:
    """Which settings the backbone yaml defines, so they are not overridden."""
    if not path:
        return set()
    config_path = Path(path)
    if not config_path.exists():
        return set()
    import yaml

    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return set(loaded) if isinstance(loaded, dict) else set()


def resolve_tunables(args, yaml_keys: set[str]) -> dict:
    """Settle each training knob as: command line, then yaml, then our default.

    Returns only the knobs that should go into ``config_dict``. A knob the yaml
    defines is left out unless the command line names it, so the yaml stays
    authoritative, which is what makes "the model side is frozen in config/"
    true rather than aspirational.
    """
    resolved = {}
    for flag, key in _FLAG_TO_KEY.items():
        given = getattr(args, flag)
        if given is not None:
            resolved[key] = given
        elif key not in yaml_keys:
            resolved[key] = TUNABLE_DEFAULTS[key]
    return resolved


def build_config_dict(args, data_root: Path, name: str, yaml_keys: set[str]) -> dict:
    """Assemble the RecBole configuration.

    ``benchmark_filename`` is what makes RecBole honour our fixed splits instead
    of resplitting the data. ``eval_args.mode: full`` forces ranking against the
    whole catalogue rather than a sampled subset, which popularity bias metrics
    require: a sampled candidate set hides exactly the concentration effect the
    study is trying to measure.
    """
    return {
        "data_path": str(data_root),
        "dataset": name,
        "benchmark_filename": ["train", "valid", "test"],
        "USER_ID_FIELD": USER,
        "ITEM_ID_FIELD": ITEM,
        "RATING_FIELD": RATING,
        "TIME_FIELD": TIME,
        "load_col": {"inter": [USER, ITEM, RATING, TIME]},
        "eval_args": {"order": "TO", "group_by": "user", "mode": "full"},
        "train_neg_sample_args": {
            "distribution": "uniform",
            "sample_num": 1,
            "alpha": 1.0,
            "dynamic": False,
            "candidate_num": 0,
        },
        "metrics": ["NDCG"],
        "topk": [20],
        "valid_metric": "NDCG@20",
        "seed": args.seed,
        "reproducibility": True,
        "show_progress": False,
        "checkpoint_dir": str(Path(args.run) / "recbole_ckpt"),
        "device": args.device,
        **resolve_tunables(args, yaml_keys),
    }


def export_topk(model, test_data, dataset, user_tokens, k: int, device, batch: int):
    """Rank the full catalogue for each user and return a long format frame.

    Lists are produced in batches because full sort scores every user against
    every item, which is a dense matrix of users by items.
    """
    from recbole.utils.case_study import full_sort_topk

    internal_uids = dataset.token2id(dataset.uid_field, np.asarray(user_tokens, dtype=str))

    frames = []
    for start in range(0, len(internal_uids), batch):
        chunk = internal_uids[start : start + batch]
        _, topk_items = full_sort_topk(chunk, model, test_data, k=k, device=device)
        item_tokens = dataset.id2token(dataset.iid_field, topk_items.cpu().numpy())
        user_chunk = dataset.id2token(dataset.uid_field, chunk)

        n_users, n_items = item_tokens.shape
        frames.append(
            pd.DataFrame(
                {
                    USER: np.repeat(user_chunk, n_items),
                    "rank": np.tile(np.arange(1, n_items + 1), n_users),
                    ITEM: item_tokens.reshape(-1),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="directory produced by prepare_data.py")
    parser.add_argument("--run", required=True, help="run directory holding train_edited.csv")
    parser.add_argument("--backbone", required=True, choices=sorted(SUPPORTED))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--topk", type=int, default=50, help="how many items to export per user")
    parser.add_argument("--config", default=None, help="optional extra RecBole yaml")
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="overrides the backbone yaml; omit to let the yaml decide",
    )
    parser.add_argument("--lr", type=float, default=None, help="overrides the yaml")
    parser.add_argument("--embedding_size", type=int, default=None, help="overrides the yaml")
    parser.add_argument("--train_batch_size", type=int, default=None, help="overrides the yaml")
    parser.add_argument("--eval_batch_size", type=int, default=None, help="overrides the yaml")
    parser.add_argument("--stopping_step", type=int, default=None, help="overrides the yaml")
    parser.add_argument("--export_batch", type=int, default=512)
    parser.add_argument("--device", default="cuda", help="cuda or cpu")
    parser.add_argument(
        "--work_dir",
        default=None,
        help="where to stage RecBole atomic files (defaults to <run>/recbole_data)",
    )
    args = parser.parse_args()

    print(_compat.report())

    # Imported here so that --help works without RecBole installed.
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_model, get_trainer, init_logger, init_seed

    data_dir = Path(args.data)
    run_dir = Path(args.run)

    train_path = run_dir / "train_edited.csv"
    if not train_path.exists():
        raise SystemExit(
            f"{train_path} not found. Run intervene.py first, or have the "
            f"pipeline that produced this run write train_edited.csv."
        )

    train = pd.read_csv(train_path, dtype=ID_DTYPE)
    valid = pd.read_csv(data_dir / "valid.csv", dtype=ID_DTYPE)
    test = pd.read_csv(data_dir / "test.csv", dtype=ID_DTYPE)

    n_duplicates = int(len(train) - len(train.drop_duplicates(subset=[USER, ITEM])))

    work_dir = Path(args.work_dir) if args.work_dir else run_dir / "recbole_data"
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = "bench"
    build_dataset_dir(train, valid, test, work_dir, dataset_name)

    config_files = [args.config] if args.config else None
    yaml_keys = read_yaml_keys(args.config)
    config = Config(
        model=args.backbone,
        config_file_list=config_files,
        config_dict=build_config_dict(args, work_dir, dataset_name, yaml_keys),
    )
    init_seed(config["seed"], config["reproducibility"])

    # Without this, RecBole's logger has no handler and the whole run is silent:
    # no dataset summary, no per-epoch line, no early stopping message. On a run
    # that takes twenty minutes there is then no way to tell training from a
    # hang, so logging is always on.
    init_logger(config)

    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    model = get_model(config["model"])(config, train_data.dataset).to(config["device"])
    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)

    best_valid_score, _ = trainer.fit(
        train_data, valid_data, saved=True, show_progress=False
    )
    model.eval()

    user_tokens = sorted(test[USER].astype(str).unique().tolist())
    topk = export_topk(
        model,
        test_data,
        dataset,
        user_tokens,
        k=args.topk,
        device=config["device"],
        batch=args.export_batch,
    )
    topk.to_csv(run_dir / "topk.csv", index=False)

    manifest_path = run_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    manifest.update(
        {
            "run_name": run_dir.name,
            "backbone": args.backbone,
            "backbone_seed": args.seed,
            "topk_exported": args.topk,
            "epochs_configured": config["epochs"],
            "best_valid_score": float(best_valid_score),
            "best_valid_result": {
                str(key): float(value)
                for key, value in dict(trainer.best_valid_result or {}).items()
            },
            "n_duplicate_pairs_in_train": n_duplicates,
            "embedding_size": config["embedding_size"],
            "learning_rate": config["learning_rate"],
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"top-{args.topk} lists for {len(user_tokens)} users -> {run_dir / 'topk.csv'}")
    print(f"best validation {config['valid_metric']}: {best_valid_score:.4f}")
    if n_duplicates:
        print(
            f"\nNOTE: the training file contains {n_duplicates} duplicate "
            f"(user, item) pairs. That is expected for the repeat_add control, "
            f"where duplication is the intervention, but it means those "
            f"interactions are effectively upweighted rather than new."
        )


if __name__ == "__main__":
    main()
