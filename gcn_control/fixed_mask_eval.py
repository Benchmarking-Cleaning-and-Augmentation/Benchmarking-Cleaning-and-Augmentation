"""Re-score BPR / LightGCN / SASRec runs with one fixed history mask for every condition.

The team pipeline (src/run_backbone.py, RecBole full_sort_topk) removes from
each user's ranking the items of the EDITED training split plus valid. The
mask therefore differs between conditions:

    a removal method un-masks the removed items. They are known non-test items
    (a test pair is never in train), so they take ranking slots and can only
    lower Recall.
    an addition method masks the added items. Because added items are filtered
    against the held out pairs (contract.heldout_pairs), they are known
    non-test items too. Masking them frees slots near the top of the ranking,
    which can only raise Recall, and more so the higher the added items rank.

SASRec (export_topk_sequential) masks the edited train plus valid the same way.

This script reloads each run's checkpoint, scores the full catalogue and masks
the ORIGINAL train plus valid for every condition, then computes the same
metrics with src/metrics.py. With --mask edited it reproduces the official
numbers (sanity check).

    python llard/analysis/fixed_mask_eval.py --dataset ml1m --runs runs/ml1m/baseline-0-BPR-s1 ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# budget_curve copy (esther): ROOT is the team pipeline checkout (BC_ROOT); metrics/_compat come from it.
ROOT = Path(os.environ.get("BC_ROOT", Path(__file__).resolve().parents[1] / "repo-coserec"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "interventions"))
import _compat  # noqa: E402
from contract import ID_DTYPE, ITEM, USER  # noqa: E402
from metrics import evaluate_run  # noqa: E402


def load_model(run: Path, device: str):
    """The run's trained RecBole model with its dataset and test loader."""
    _compat.patch_recbole()
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_model, init_seed

    want = json.loads((run / "manifest.json").read_text()).get("best_valid_score")
    ckpt = None
    for path in sorted((run / "recbole_ckpt").glob("*.pth"), key=lambda p: p.stat().st_mtime, reverse=True):
        c = torch.load(path, map_location="cpu", weights_only=False)
        if want is None or abs(float(c["best_valid_score"]) - float(want)) < 5e-5:
            ckpt = c
            break
    if ckpt is None:
        raise SystemExit(f"{run}: no checkpoint matches best_valid_score {want}")
    config = ckpt["config"]
    config["device"] = torch.device(device)
    # Runs renamed after training (llard_head -> llard_head_drop) keep the old path inside.
    config["data_path"] = str(run / "recbole_data" / config["dataset"])
    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, _, test_data = data_preparation(config, dataset)
    model = get_model(config["model"])(config, train_data.dataset).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.load_other_parameter(ckpt.get("other_parameter"))
    model.eval()
    return config, dataset, test_data, model


def load_embeddings(config, dataset, model):
    with torch.no_grad():
        if config["model"] == "LightGCN":
            ue, ie = model.forward()
        else:
            ue, ie = model.user_embedding.weight, model.item_embedding.weight
    users = dataset.field2id_token[config["USER_ID_FIELD"]]
    items = dataset.field2id_token[config["ITEM_ID_FIELD"]]
    return ({str(t): k for k, t in enumerate(users) if k > 0},
            np.array([str(t) for t in items], dtype=object), ue.float(), ie.float())


def topk_sequential(dataset, test_data, model, history: dict, users: list, k: int, device: str):
    """SASRec: the team's own export (src/run_backbone.py) with the given history as mask."""
    from run_backbone import export_topk_sequential

    with torch.no_grad():
        frame = export_topk_sequential(model, test_data, dataset, users, history, k=k, device=device, batch=2048)
    return {u: g.sort_values("rank")[ITEM].astype(str).tolist() for u, g in frame.groupby(USER, sort=False)}


def topk_with_mask(u2k, k2i, ue, ie, history: dict, users: list, k: int, device: str, batch: int = 4096):
    i2k = {t: j for j, t in enumerate(k2i) if j > 0}
    out = {}
    for s in range(0, len(users), batch):
        chunk = users[s : s + batch]
        sc = ue[torch.tensor([u2k[u] for u in chunk], device=device)] @ ie.T
        sc[:, 0] = -torch.inf
        rows, cols = [], []
        for r, u in enumerate(chunk):
            idx = [i2k[i] for i in history.get(u, ()) if i in i2k]
            rows += [r] * len(idx)
            cols += idx
        sc[torch.tensor(rows, dtype=torch.long, device=device), torch.tensor(cols, dtype=torch.long, device=device)] = -torch.inf
        top = torch.topk(sc, k, dim=1).indices.cpu().numpy()
        for r, u in enumerate(chunk):
            out[u] = list(k2i[top[r]])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--mask", choices=["original", "edited", "both"], default="both")
    ap.add_argument("--out", default=None, help="csv to append rows to")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    data = ROOT / "data" / a.dataset
    stats = pd.read_csv(data / "item_stats.csv", dtype=ID_DTYPE)
    test = pd.read_csv(data / "test.csv", dtype=ID_DTYPE)
    valid = pd.read_csv(data / "valid.csv", dtype=ID_DTYPE, usecols=[USER, ITEM])
    train = pd.read_csv(data / "train.csv", dtype=ID_DTYPE, usecols=[USER, ITEM])
    popularity = dict(zip(stats[ITEM], stats["train_count"]))
    universe = stats[ITEM].tolist()
    tail = set(stats.loc[stats["group"] == "tail", ITEM])
    truth = {u: set(g[ITEM]) for u, g in test.groupby(USER, sort=False)}
    users = sorted(truth)

    def hist(tr):
        h = pd.concat([tr, valid], ignore_index=True)
        return {u: g[ITEM].tolist() for u, g in h.groupby(USER, sort=False)}

    original = hist(train)
    rows = []
    for run in map(Path, a.runs):
        config, dataset, test_data, model = load_model(run, a.device)
        sequential = config["model"] == "SASRec"
        if not sequential:
            u2k, k2i, ue, ie = load_embeddings(config, dataset, model)
        masks = ["original", "edited"] if a.mask == "both" else [a.mask]
        for m in masks:
            if m == "original":
                h = original
            else:
                h = hist(pd.read_csv(run / "train_edited.csv", dtype=ID_DTYPE, usecols=[USER, ITEM]))
            if sequential:
                topk = topk_sequential(dataset, test_data, model, h, users, 20, a.device)
            else:
                topk = topk_with_mask(u2k, k2i, ue, ie, h, users, 20, a.device)
            met = evaluate_run(topk, truth, popularity, universe, tail, ks=(20,))
            rows.append({"dataset": a.dataset, "run": run.name, "mask": m, **met})
            print(run.name, m, {k: round(v, 4) for k, v in met.items() if k in ("recall@20", "tail_recall@20", "coverage@20")}, flush=True)
    df = pd.DataFrame(rows)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, mode="a", header=not out.exists(), index=False)


if __name__ == "__main__":
    main()
