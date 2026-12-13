"""Run the official zc-97/HSD model as a fixed-budget train-only intervention.

Install the benchmark's existing runtime requirements and check out the HSD
revision printed by --help into .hsd-upstream (or set HSD_REPO). The
corresponding GitHub source ZIP also works. Fit once per
dataset and seed, then use --reuse_from in each downstream backbone job.

The official model, GRU4Rec submodel, curriculum trainer and sampled hard
mask are used at the pinned revision. Input batching, handling of singleton
batches, mask compaction, and exporting a single fixed-budget edit are
benchmark adapters. See https://github.com/zc-97/HSD.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from contract import ID_DTYPE, ITEM, TIME, USER, add_standard_args, load_inputs, write_outputs

ROOT = Path(__file__).resolve().parents[2]
HSD_URL = "https://github.com/zc-97/HSD"
HSD_COMMIT = "9c146a0829bdde98fcca7b3076fef40a00690580"
VARIANT = "official_hsd_fixed_budget_v1"
# Hashes of the upstream inputs used by the adapter, with LF line endings.
HSD_FILES = {
    "HsdUtils/utils.py": "49aa2ed9e5bf16f5f5acef1ba2e28f188e242ef2d8169cb9eb701b028b36f4df",
    "Triainer/HsdTrainer.py": "269750cabf050bb04af87060df95cb3a97e361f5c3ebd954f16b02436773f3e5",
    "config/text.yml": "82cff748190d18b500ab14084506f005aa530c959c2bab9c4efd658685031977",
    "model/gru4rec.py": "e649a1b0fae463b6961086684fcacba3b22e1b329ca9659a4db09746192ff35c",
    "model/hsd.py": "5dcf91af424afaf3e0b0e10ade69fe5dc9800ec09f6edf7cb659db6716037d40",
}


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def import_upstream(repo):
    for filename, expected in HSD_FILES.items():
        path = repo / filename
        if path.is_file():
            actual = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            if expected == actual:
                continue
        raise SystemExit(
            f"Missing or unexpected official HSD file: {path}\n"
            f"Download {HSD_URL}/archive/{HSD_COMMIT}.zip, extract it, "
            "and point --hsd_repo at the extracted directory."
        )

    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(repo))
    from _compat import patch_recbole
    patch_recbole()

    import torch
    from model.hsd import HSD
    from Triainer.HsdTrainer import HsdTrainer

    class BenchmarkHSD(HSD):
        def method_name(self, generated_seq, generated_seq_emb):
            # Same left compaction as upstream, including duplicate item IDs.
            # The upstream loop indexes its first kept item unconditionally.
            keep = generated_seq.gt(0)
            rows, columns = torch.where(keep)
            new_columns = keep.long().cumsum(dim=1)[rows, columns] - 1
            clean_items = torch.zeros_like(generated_seq)
            clean_vectors = torch.zeros_like(generated_seq_emb)
            clean_items[rows, new_columns] = generated_seq[rows, columns]
            clean_vectors[rows, new_columns] = generated_seq_emb[rows, columns]
            self.removed_positions = ~keep
            return clean_items, clean_vectors

        @torch.no_grad()
        def score_train_history(self, sequences, lengths, users):
            mask = sequences.gt(0).float().unsqueeze(-1)
            _, sequence_scores, _, _ = self.seq_level_consistency(
                sequences, lengths.unsqueeze(1), mask, train_flag=False
            )
            user_scores, _, _ = self.item_level_consistency(
                self.item_embedding(sequences), self.user_embedding(users.unsqueeze(-1)), mask
            )
            # Let upstream Gumbel sampling and the AND rule produce the hard mask.
            self.generate_pos_seq(sequences, lengths.unsqueeze(1), user_scores, sequence_scores, mask)
            score = user_scores.softmax(dim=-1)[..., 1] * sequence_scores.softmax(dim=-1)[..., 1]
            return self.removed_positions, score

    return torch, HSD, BenchmarkHSD, HsdTrainer


class TrainHistory:
    def __init__(self, train, max_len):
        user_codes, unique_users = pd.factorize(train[USER], sort=True)
        item_codes, unique_items = pd.factorize(train[ITEM], sort=True)
        self.order = np.lexsort((np.arange(len(train)), train[TIME].to_numpy(), user_codes))
        self.users = user_codes[self.order] + 1
        self.items = item_codes[self.order] + 1
        self.n_users, self.n_items = len(unique_users) + 1, len(unique_items) + 1
        self.max_len = max_len
        starts = np.flatnonzero(np.r_[True, self.users[1:] != self.users[:-1]])
        ends = np.r_[starts[1:], len(train)]
        self.user_start = np.repeat(starts, ends - starts)
        self.pairs = np.unique(self.users * self.n_items + self.items)
        self.seen_counts = np.bincount(self.pairs // self.n_items, minlength=self.n_users)
        self.pairs = np.r_[self.pairs, np.iinfo(np.int64).max]

        positions = np.arange(len(train))
        can_sample = self.seen_counts[self.users] < self.n_items - 1
        self.targets = positions[(positions > self.user_start) & can_sample]
        if self.targets.size == 0:
            raise SystemExit("HSD needs a train sequence with a next item and at least one unobserved item.")

        # Every original row receives one score from a nonoverlapping window.
        blocks = [np.arange(start, end, max_len) for start, end in zip(starts, ends)]
        self.score_starts = np.concatenate(blocks)
        self.score_ends = np.minimum(self.score_starts + max_len, np.repeat(ends, [len(b) for b in blocks]))

    def num(self, field):
        return {USER: self.n_users, ITEM: self.n_items}[field]

    def batch(self, starts, ends):
        lengths = ends - starts
        columns = np.arange(self.max_len)
        live = columns < lengths[:, None]
        rows = np.where(live, starts[:, None] + columns, 0)
        return rows, live, np.where(live, self.items[rows], 0), lengths

    def sample_negatives(self, users, rng):
        negatives = rng.integers(1, self.n_items, size=len(users))
        for _ in range(64):
            keys = users * self.n_items + negatives
            observed = self.pairs[np.searchsorted(self.pairs, keys)] == keys
            if not observed.any():
                return negatives
            negatives[observed] = rng.integers(1, self.n_items, size=int(observed.sum()))
        # Extremely dense users may have only one unobserved item.
        catalog = np.arange(1, self.n_items)
        for i in np.flatnonzero(observed):
            user_start = users[i] * self.n_items
            left, right = np.searchsorted(self.pairs, [user_start, user_start + self.n_items])
            unseen = np.setdiff1d(catalog, self.pairs[left:right] - user_start, assume_unique=True)
            negatives[i] = rng.choice(unseen)
        return negatives


class HsdTrainBatches:
    def __init__(self, history, model, batch_size, rng):
        self.history = history
        self.model = model
        self.batch_size = batch_size
        self.rng = rng

    def __len__(self):
        return (len(self.history.targets) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        from recbole.data.interaction import Interaction

        history = self.history
        model = self.model
        targets = self.rng.permutation(history.targets)
        for start in range(0, len(targets), self.batch_size):
            end = targets[start:start + self.batch_size]
            # Upstream indiscriminate squeeze() assumes at least two examples.
            if len(end) == 1:
                end = np.repeat(end, 2)
            starts = np.maximum(history.user_start[end], end - history.max_len)
            _, _, items, lengths = history.batch(starts, end)
            users = history.users[end]
            yield Interaction({
                model.USER_ID: users,
                model.ITEM_ID: history.items[end],
                model.ITEM_SEQ: items,
                model.ITEM_SEQ_LEN: lengths,
                model.NEG_ITEM_ID: history.sample_negatives(users, self.rng),
            })


def fit_and_score(train, args, repo):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch, original_class, model_class, trainer_class = import_upstream(repo)
    from recbole.config import Config
    from recbole.utils import init_seed

    rng = np.random.default_rng(args.seed)
    history = TrainHistory(train, args.max_len)
    config = Config(
        model=original_class, dataset="benchmark_hsd",
        config_file_list=[str(repo / "config" / "text.yml")],
        config_dict={
            "sub_model": "GRU4Rec", "load_pre_train_emb": False,
            "seed": args.seed, "use_gpu": args.device != "cpu", "gpu_id": "0",
            "epochs": args.epochs, "train_batch_size": args.batch_size,
            "MAX_ITEM_LIST_LENGTH": args.max_len, "embedding_size": 100, "hidden_size": 100,
            "loss_type": "BPR", "learning_rate": 0.001, "weight_decay": 0.0,
            "train_neg_sample_args": {"distribution": "uniform", "sample_num": 1},
            "our_ae_drop_out": 0.3, "our_att_drop_out": 0.2,
            "gumbel_temperature": 0.5, "is_gumbel_tau_anneal": True,
            "checkpoint_dir": str(Path(args.out).resolve() / "hsd_checkpoint"),
        },
    )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this Python environment. Use --device cpu.")
    init_seed(args.seed, reproducibility=True)
    torch.use_deterministic_algorithms(True)
    model = model_class(config, history).to(config["device"])
    trainer = trainer_class(config, model)
    batches = HsdTrainBatches(history, model, args.batch_size, rng)
    print(f"Official HSD {HSD_COMMIT[:10]}: {len(train):,} rows, {len(history.targets):,} train targets", flush=True)
    for epoch in range(args.epochs):
        loss, kept, _, _ = trainer._train_epoch(batches, epoch)
        print(f"HSD epoch {epoch + 1}/{args.epochs}: loss={loss:.6f}, kept={kept:.2f}%", flush=True)
    if trainer.tensorboard is not None:
        trainer.tensorboard.close()

    model.eval()
    flagged = np.empty(len(train), dtype=bool)
    confidence = np.empty(len(train), dtype=np.float64)
    for start in range(0, len(history.score_starts), args.batch_size):
        starts = history.score_starts[start:start + args.batch_size]
        ends = history.score_ends[start:start + args.batch_size]
        single = len(starts) == 1
        if single:
            starts, ends = np.repeat(starts, 2), np.repeat(ends, 2)
        rows, live, items, lengths = history.batch(starts, ends)
        masks, scores = model.score_train_history(
            torch.as_tensor(items, device=model.device),
            torch.as_tensor(lengths, device=model.device),
            torch.as_tensor(history.users[starts], device=model.device),
        )
        if single:
            live[1] = False
        original_rows = history.order[rows[live]]
        flagged[original_rows] = masks.cpu().numpy()[live]
        confidence[original_rows] = scores.cpu().numpy()[live]
    if not np.isfinite(confidence).all():
        raise SystemExit("HSD produced non-finite scores.")

    return flagged, confidence, str(torch.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"HSD revision: {HSD_COMMIT}")
    add_standard_args(parser)
    parser.add_argument("--hsd_repo", type=Path, default=Path(os.environ.get("HSD_REPO", ROOT / ".hsd-upstream")))
    parser.add_argument("--device", choices=("cpu", "cuda"), default=os.environ.get("HSD_DEVICE", "cpu"))
    parser.add_argument("--epochs", type=int, default=8, help="fixed train-only HSD fitting epochs")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_len", type=int, default=None, help="defaults to 200 for ML-1M, 50 otherwise")
    parser.add_argument("--reuse_from", type=Path, help="copy an already prepared official HSD edit")
    args = parser.parse_args()
    if args.max_len is None:
        name = Path(args.data).resolve().name.lower().replace("-", "").replace("_", "")
        args.max_len = 200 if name in {"ml1m", "movielens1m"} else 50
    if args.epochs < 1 or args.batch_size < 2 or args.max_len < 2:
        parser.error("use positive epochs, and batch_size and max_len of at least 2")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    if args.budget is None and args.budget_frac is None:
        parser.error("pass --budget or --budget_frac")
    if args.budget_frac is not None and not 0 <= args.budget_frac <= 1:
        parser.error("budget_frac must be between 0 and 1")

    train, _, budget = load_inputs(args)
    if not 0 <= budget <= len(train):
        parser.error(f"budget must be between 0 and {len(train):,} rows")
    if train[[USER, ITEM, TIME]].isna().any().any():
        parser.error("train.csv contains missing user IDs, item IDs, or timestamps")
    metadata = {
        "hsd_variant": VARIANT, "hsd_upstream_commit": HSD_COMMIT,
        "hsd_train_sha256": digest(Path(args.data) / "train.csv"),
    }
    if args.reuse_from:
        if args.reuse_from.resolve() == Path(args.out).resolve():
            parser.error("choose separate --reuse_from and --out directories")
        source = json.loads((args.reuse_from / "manifest.json").read_text(encoding="utf-8"))
        expected = dict(metadata, method="hsd", direction="remove", seed=args.seed,
                        budget_requested=budget, n_edits_actual=budget, n_train_before=len(train))
        if any(source.get(key) != value for key, value in expected.items()):
            parser.error("source manifest does not match this train file, budget, seed, or official HSD version")
        edited = pd.read_csv(args.reuse_from / "train_edited.csv", dtype=ID_DTYPE)
        metadata = {key: value for key, value in source.items() if key.startswith("hsd_")}
    elif budget == 0:
        edited = train.copy()
    else:
        flagged, confidence, torch_version = fit_and_score(train, args, args.hsd_repo.resolve())
        order = np.lexsort((np.random.default_rng(args.seed).permutation(len(train)), -confidence, ~flagged))
        selected = order[:budget]
        keep = np.ones(len(train), dtype=bool)
        keep[selected] = False
        edited = train.iloc[keep].reset_index(drop=True)
        metadata.update(
            hsd_device=args.device, hsd_epochs=args.epochs, hsd_batch_size=args.batch_size,
            hsd_max_len=args.max_len, hsd_sub_model="GRU4Rec", hsd_torch_version=torch_version,
            hsd_n_flagged=int(flagged.sum()), hsd_n_flagged_removed=int(flagged[selected].sum()),
        )
    if len(train) - len(edited) != budget:
        parser.error("prepared data has the wrong deletion count")
    write_outputs(args, train, edited, method="hsd", direction="remove", extra=metadata)


if __name__ == "__main__":
    main()
