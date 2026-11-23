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
from sequences import SEQ, build_sequence_dataset_dir

USER = "user_id"
ITEM = "item_id"
TIME = "timestamp"
RATING = "rating"

# Item and user ids are tokens, not numbers. Reading them as strings keeps
# leading zeros (Amazon ASINs such as 0205616461 have them) and guarantees
# that every file in the pipeline agrees on how an id compares.
ID_DTYPE = {"user_id": str, "item_id": str}

# The backbones the study commits to. Each has a frozen configuration under
# config/, which is what makes "only the data edit changed" true. Adding another
# one means adding its yaml alongside and recording a baseline for it; without
# the yaml it would silently train on RecBole's defaults while every other
# condition uses pinned ones.
#
# The value is how the data has to be shaped for it. A "general" model consumes
# interactions as independent pairs; a "sequential" one consumes them as ordered
# histories, which changes the atomic files and how a top-K list is produced.
# src/sequences.py builds the sequential form from the same fixed splits, so the
# two share everything except that one step.
#
# ItemKNN and the other TRADITIONAL models are out: they have no learning rate
# and no negative sampling, so the training configuration below does not apply.
SUPPORTED = {
    "BPR": "general",
    "LightGCN": "general",
    "SASRec": "sequential",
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
    # RecBole default: validate after every epoch
    "eval_step": 1,
}

# command line flag -> RecBole config key
_FLAG_TO_KEY = {
    "epochs": "epochs",
    "lr": "learning_rate",
    "embedding_size": "embedding_size",
    "train_batch_size": "train_batch_size",
    "eval_batch_size": "eval_batch_size",
    "stopping_step": "stopping_step",
    "eval_step": "eval_step",
}


def read_yaml(path: str | None) -> dict:
    """The backbone yaml as a plain dict, or empty if there is not one."""
    if not path:
        return {}
    config_path = Path(path)
    if not config_path.exists():
        return {}
    import yaml

    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return loaded if isinstance(loaded, dict) else {}


def read_yaml_keys(path: str | None) -> set[str]:
    """Which settings the backbone yaml defines, so they are not overridden."""
    return set(read_yaml(path))


# How many recent items a sequential history keeps when neither the command line
# nor the backbone yaml says. 50 is SASRec's own default and what the paper's
# numbers were produced with.
MAX_LEN_DEFAULT = 50


def resolve_max_len(args, yaml_values: dict) -> int:
    """Settle the history length as: command line, then yaml, then our default.

    Unlike the knobs in ``resolve_tunables`` this one cannot simply be left out
    of ``config_dict``, because the atomic files are built with it too and the
    two have to agree: a history truncated to 50 items read by a model told to
    expect 200 would be silently padded, and one truncated to 200 read by a
    model expecting 50 would be silently cut. So it is resolved once here and
    the same number is handed to both.
    """
    if args.max_len is not None:
        return int(args.max_len)
    return int(yaml_values.get("MAX_ITEM_LIST_LENGTH", MAX_LEN_DEFAULT))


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


def build_config_dict(
    args, data_root: Path, name: str, yaml_keys: set[str], max_len: int = MAX_LEN_DEFAULT
) -> dict:
    """Assemble the RecBole configuration.

    ``benchmark_filename`` is what makes RecBole honour our fixed splits instead
    of resplitting the data. ``eval_args.mode: full`` forces ranking against the
    whole catalogue rather than a sampled subset, which popularity bias metrics
    require: a sampled candidate set hides exactly the concentration effect the
    study is trying to measure.
    """
    shared = {
        "data_path": str(data_root),
        "dataset": name,
        "benchmark_filename": ["train", "valid", "test"],
        "USER_ID_FIELD": USER,
        "ITEM_ID_FIELD": ITEM,
        "eval_args": {"order": "TO", "group_by": "user", "mode": "full"},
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

    if SUPPORTED[args.backbone] == "sequential":
        # The sequential files carry a history and a target rather than a rating
        # and a timestamp, so those two fields are not declared at all.
        #
        # alias_of_item_id is not optional and not cosmetic. RecBole gives every
        # token field its own id space unless it is told two fields share one.
        # Normally it builds the history column itself, after remapping, so the
        # question never arises; here the column is read from a file as raw
        # tokens. Without the alias, item "i5" would get one internal id in
        # item_id and a different one in item_id_list, and the model would train
        # on histories that point at the wrong items. Nothing raises: RecBole
        # would simply build a second, smaller vocabulary and train happily.
        #
        # loss_type and train_neg_sample_args are deliberately NOT set here.
        # They belong together (a full softmax takes no negatives, a BPR loss
        # requires them) and config/sasrec.yaml owns both, so that editing the
        # yaml actually changes the run. See resolve_tunables for the same point.
        return {
            **shared,
            "LIST_SUFFIX": "_list",
            "ITEM_LIST_LENGTH_FIELD": "item_length",
            "MAX_ITEM_LIST_LENGTH": max_len,
            "alias_of_item_id": [SEQ],
            "load_col": {"inter": [USER, SEQ, ITEM]},
        }

    return {
        **shared,
        "RATING_FIELD": RATING,
        "TIME_FIELD": TIME,
        "load_col": {"inter": [USER, ITEM, RATING, TIME]},
        "train_neg_sample_args": {
            "distribution": "uniform",
            "sample_num": 1,
            "alpha": 1.0,
            "dynamic": False,
            "candidate_num": 0,
        },
    }


# Split modes under which "what comes next" is a meaningful question, because
# a user's test items all come after their training items in time.
#
#   temporal              prepare_data.py's per-user chronological split
#   leave_last_out_given  prepare_presplit.py, for a benchmark that ships its
#                         own leave-last-out splits (Amazon Reviews 2023)
#
# A mode not listed here is rejected for a sequential backbone rather than
# assumed safe, so adding a new split mode forces a decision about it.
TEMPORAL_SPLITS = ("temporal", "leave_last_out_given")


def require_temporal_split(data_dir: Path, backbone: str) -> None:
    """Refuse to train a sequential backbone on a non-chronological split.

    A sequential model is asked "given this history, what comes next". Under
    ``prepare_data.py --split random`` a user's test items are drawn from
    anywhere in their timeline, so an item in the test set can predate items in
    the input history. The question then has no meaning, and the model would
    still train and still produce a plausible looking results row.

    Nothing else in the pipeline cares which split mode was used, so this is
    checked here rather than in prepare_data.py.
    """
    meta_path = data_dir / "meta.json"
    if not meta_path.exists():
        return
    mode = json.loads(meta_path.read_text(encoding="utf-8")).get("split")
    if mode is not None and mode not in TEMPORAL_SPLITS:
        raise SystemExit(
            f"{backbone} is a sequential model but {data_dir} was prepared with "
            f"split={mode}, which is not chronological. A non-chronological "
            f"split puts a user's test items anywhere in their timeline, so an "
            f"input history can contain interactions that came after the item "
            f"being predicted and 'what comes next' stops meaning anything. "
            f"Re-run prepare_data.py with --split temporal, or use a general "
            f"backbone "
            f"({', '.join(n for n, kind in SUPPORTED.items() if kind == 'general')})."
        )


def load_best_checkpoint(trainer, model, device) -> int | None:
    """Put the best validation epoch's weights back into the model.

    ``trainer.fit`` saves a checkpoint every time validation improves, but it
    does not reload it when it returns. The model left in memory is whichever
    epoch happened to run last, which with ``stopping_step: 10`` is ten epochs
    past the best one. Exporting from it means the lists come from an
    overtrained model while ``best_valid_score`` in the manifest describes a
    different one, and neither the run nor the results table says so.

    RecBole does this reload itself inside ``trainer.evaluate``. This pipeline
    does not call ``evaluate`` -- scoring is deliberately its own -- so the
    reload has to happen here.

    Returns the epoch the weights come from, for the manifest.
    """
    import torch

    checkpoint_file = Path(trainer.saved_model_file)
    if not checkpoint_file.exists():
        print(
            f"WARNING: no checkpoint at {checkpoint_file}, so the exported "
            f"lists come from the last epoch rather than the best one."
        )
        return None

    # weights_only defaults to True from torch 2.6 and the checkpoint holds a
    # RecBole Config object, so it has to be switched off. The file is one this
    # process wrote seconds ago.
    checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.load_other_parameter(checkpoint.get("other_parameter"))
    epoch = checkpoint.get("epoch")
    print(f"restored the best validation epoch ({epoch}) from {checkpoint_file.name}")
    return int(epoch) if epoch is not None else None


def export_topk_sequential(
    model, test_data, dataset, user_tokens, seen: dict, k: int, device, batch: int
):
    """Rank the full catalogue for each user of a sequential model.

    This cannot reuse ``full_sort_topk``. That helper masks out each user's
    training history so a model cannot score by re-recommending what the user
    already consumed, but it only does so for general recommenders; for a
    sequential dataset it leaves the history unmasked. SASRec would then be
    free to return items the input sequence just showed it, and its Recall and
    Coverage would not mean the same thing as the other backbones'.

    So the scores are taken raw and the history is masked here, from the same
    files the model was trained on.
    """
    import torch
    from recbole.utils.case_study import full_sort_scores

    # token -> internal id, built once. token2id raises on an unknown token,
    # and an aggressive cleaning method can leave an item out of the run
    # entirely, so a lookup that tolerates misses is safer here.
    item_to_id = {
        token: index
        for index, token in enumerate(dataset.field2id_token[dataset.iid_field])
    }
    internal_uids = dataset.token2id(dataset.uid_field, np.asarray(user_tokens, dtype=str))

    frames = []
    for start in range(0, len(internal_uids), batch):
        chunk = internal_uids[start : start + batch]
        scores = full_sort_scores(chunk, model, test_data, device=device)

        # RecBole finds a sequential user's row by matching the test file, and
        # returns one score row per match. A user with no test row contributes
        # nothing and every later row shifts up by one, which would attribute
        # one user's recommendations to another without raising. sequences.py
        # guarantees one row per user, so this only fires if that broke.
        if scores.shape[0] != len(chunk):
            raise SystemExit(
                f"RecBole returned {scores.shape[0]} score rows for "
                f"{len(chunk)} users. The test atomic file must hold exactly "
                f"one row per user; see sequences.build_sequences."
            )

        user_chunk = dataset.id2token(dataset.uid_field, chunk)
        for row, user in enumerate(np.atleast_1d(user_chunk)):
            columns = [
                item_to_id[item] for item in seen.get(str(user), ()) if item in item_to_id
            ]
            if columns:
                scores[row, columns] = -float("inf")

        topk_items = torch.topk(scores, k, dim=-1).indices
        item_tokens = dataset.id2token(dataset.iid_field, topk_items.cpu().numpy())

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
    parser.add_argument("--resume_checkpoint", default=None,
                        help="restore model, optimizer, epoch and validation state")
    parser.add_argument(
        "--export_only", default=None, metavar="CKPT",
        help="skip training: load this checkpoint (.pth) and only export top-K. "
        "Use with --topk_out so the run's own topk.csv and manifest stay untouched.",
    )
    parser.add_argument(
        "--topk_out", default=None,
        help="where to write the top-K lists (default: <run>/topk.csv)",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="overrides the backbone yaml; omit to let the yaml decide",
    )
    parser.add_argument("--lr", type=float, default=None, help="overrides the yaml")
    parser.add_argument("--embedding_size", type=int, default=None, help="overrides the yaml")
    parser.add_argument("--train_batch_size", type=int, default=None, help="overrides the yaml")
    parser.add_argument("--eval_batch_size", type=int, default=None, help="overrides the yaml")
    parser.add_argument("--stopping_step", type=int, default=None, help="overrides the yaml")
    parser.add_argument(
        "--eval_step", type=int, default=None,
        help="validate every N epochs (overrides the yaml). Large datasets such as "
        "Amazon Video Games use 5, since one full-ranking validation costs minutes",
    )
    parser.add_argument("--export_batch", type=int, default=512)
    parser.add_argument(
        "--max_len", type=int, default=None,
        help=(
            "sequential backbones only: how many recent items a history keeps; "
            "omit to let config/sasrec.yaml decide"
        ),
    )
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

    # Has to happen after the import, unlike the NumPy and SciPy shims. One of
    # the two calls it corrects fails silently, so it is applied for every
    # backbone rather than only the sequential ones.
    print(_compat.patch_recbole())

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

    yaml_values = read_yaml(args.config)
    yaml_keys = set(yaml_values)
    is_sequential = SUPPORTED[args.backbone] == "sequential"
    max_len = resolve_max_len(args, yaml_values)

    work_dir = Path(args.work_dir) if args.work_dir else run_dir / "recbole_data"
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = "bench"

    # A sequential backbone needs the same interactions reshaped into ordered
    # histories. The splits themselves are untouched: sequences.py reads these
    # very frames and only changes how a row is laid out.
    if is_sequential:
        require_temporal_split(data_dir, args.backbone)
        _, sequences = build_sequence_dataset_dir(
            train, valid, test, work_dir, dataset_name, max_len=max_len
        )
        print(
            "sequence tables: "
            + "  ".join(
                f"{name} {len(frame):,}행" for name, frame in sequences.items()
            )
            + f"  (max_len={max_len})"
        )
    else:
        build_dataset_dir(train, valid, test, work_dir, dataset_name)

    config_files = [args.config] if args.config else None
    config = Config(
        model=args.backbone,
        config_file_list=config_files,
        config_dict=build_config_dict(
            args, work_dir, dataset_name, yaml_keys, max_len=max_len
        ),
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

    if args.export_only:
        # Same dataset construction as training, so RecBole's token -> id
        # mapping matches the one the checkpoint was trained with.
        trainer.saved_model_file = args.export_only
        best_epoch = load_best_checkpoint(trainer, model, config["device"])
        if best_epoch is None:
            raise SystemExit(f"checkpoint {args.export_only} could not be loaded")
    else:
        if args.resume_checkpoint:
            from resume_training import restore_training
            resume_info = restore_training(trainer, args.resume_checkpoint, train_data, valid_data)
            (run_dir / "resume-info.json").write_text(
                json.dumps(resume_info, indent=2), encoding="utf-8"
            )
        from resume_training import recovery_callback
        best_valid_score, _ = trainer.fit(
            train_data, valid_data, saved=True, show_progress=False,
            callback_fn=recovery_callback(trainer, train_data, valid_data, run_dir),
        )
        best_epoch = load_best_checkpoint(trainer, model, config["device"])
    model.eval()

    user_tokens = sorted(test[USER].astype(str).unique().tolist())
    if is_sequential:
        # The history a sequential model must not re-recommend is everything it
        # was shown: the edited training split plus validation. Built from the
        # same frames the atomic files were written from, so the mask and the
        # input cannot drift apart.
        history = pd.concat([train[[USER, ITEM]], valid[[USER, ITEM]]], ignore_index=True)
        seen = {
            str(user): group[ITEM].astype(str).tolist()
            for user, group in history.groupby(USER, sort=False)
        }
        topk = export_topk_sequential(
            model,
            test_data,
            dataset,
            user_tokens,
            seen,
            k=args.topk,
            device=config["device"],
            batch=args.export_batch,
        )
    else:
        topk = export_topk(
            model,
            test_data,
            dataset,
            user_tokens,
            k=args.topk,
            device=config["device"],
            batch=args.export_batch,
        )
    if args.export_only:
        out = Path(args.topk_out) if args.topk_out else run_dir / "topk.csv"
        topk.to_csv(out, index=False)
        print(f"top-{args.topk} lists from epoch {best_epoch} -> {out}")
        return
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
            "eval_step": config["eval_step"],
            "stopping_step": config["stopping_step"],
            # which epoch the exported lists actually come from; -1 means the
            # run was configured with no training at all
            "best_epoch": best_epoch,
            "best_valid_score": float(best_valid_score),
            "best_valid_result": {
                str(key): float(value)
                for key, value in dict(trainer.best_valid_result or {}).items()
            },
            "n_duplicate_pairs_in_train": n_duplicates,
            "embedding_size": config["embedding_size"],
            "learning_rate": config["learning_rate"],
            # blank for a general backbone, where a history length means nothing
            "max_item_list_length": max_len if is_sequential else None,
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
