"""Teacher signal for the consensus edit: a trained LightGCN scores the data once.

The consensus edit (src/interventions/consensus_swap.py and its two halves)
changes a training interaction only where two independent views agree:

    the LLM view          LLaRD knowledge (edge_scores.csv tier, preference-embedding cosine)
    the collaborative view this file: the unchanged-data LightGCN baseline of the same seed

It reads the RecBole checkpoint of runs/<ds>/baseline-0-LightGCN-s<seed> (trained
on the unchanged train split, early-stopped on valid, the test split never seen)
and writes, under data/<ds>/llard/teacher_s<seed>/,

    edge_pct.csv    user_id, item_id, teacher_pct
                    for every training interaction: the percentile of the
                    teacher's score among that user's own training items
                    (0 = the item the teacher finds least plausible for the
                    user, 1 = most plausible). Ties share the mean rank.
    tail_cands.csv  user_id, item_id, rank, teacher_score, cos, item_has_profile, user_cos_median
                    per user, the teacher's top --n_cands TAIL items (team split,
                    item_stats.csv) that are not in the user's train, valid or
                    test pairs (contract.heldout_pairs), with the LLaRD cosine
                    between the user's and the item's preference embeddings and
                    the median of that cosine over the user's training items
                    that have an LLM profile (item_has_profile False: the LLM
                    wrote "None", the cosine is uninformative).
    stats.json      what was read and summary numbers

    python llard/teacher_scores.py --dataset ml1m --seed 1 --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# budget_curve copy (esther): ROOT is the team pipeline checkout (BC_ROOT), code comes from this folder.
ROOT = Path(os.environ.get("BC_ROOT", Path(__file__).resolve().parents[1] / "repo-coserec"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "interventions"))
from contract import ID_DTYPE, ITEM, USER, heldout_pairs  # noqa: E402


def load_teacher(run: Path, device: str):
    """Final LightGCN user and item embeddings, keyed by the team's string ids."""
    # Same RecBole set-up as src/run_backbone.py (the team's compatibility patches).
    sys.path.insert(0, str(ROOT / "src"))
    import _compat

    _compat.patch_recbole()
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_model, init_seed

    # A restarted run leaves an older checkpoint behind. Use the one whose best
    # valid score is the manifest's (the run that wrote topk.csv), newest first.
    ckpts = sorted((run / "recbole_ckpt").glob("*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    want = json.loads((run / "manifest.json").read_text()).get("best_valid_score")
    ckpt = None
    for path in ckpts:
        c = torch.load(path, map_location="cpu", weights_only=False)
        if want is None or abs(float(c["best_valid_score"]) - float(want)) < 5e-5:
            ckpt, ckpts = c, [path]
            break
    if ckpt is None:
        raise SystemExit(f"no checkpoint in {run / 'recbole_ckpt'} matches best_valid_score {want}")
    config = ckpt["config"]
    config["device"] = torch.device(device)
    config["data_path"] = str(run / "recbole_data" / config["dataset"])  # budget_curve: absolute, cwd-independent
    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, _, _ = data_preparation(config, dataset)
    model = get_model(config["model"])(config, train_data.dataset).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.load_other_parameter(ckpt.get("other_parameter"))
    model.eval()
    with torch.no_grad():
        user_e, item_e = model.forward()
    users = dataset.field2id_token[config["USER_ID_FIELD"]]
    items = dataset.field2id_token[config["ITEM_ID_FIELD"]]
    # id 0 is RecBole's padding token
    return (
        {str(t): k for k, t in enumerate(users) if k > 0},
        {str(t): k for k, t in enumerate(items) if k > 0},
        user_e.float(),
        item_e.float(),
        str(ckpts[0]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n_cands", type=int, default=30, help="tail candidates kept per user")
    parser.add_argument("--batch", type=int, default=2048, help="users scored at once")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--run", default=None, help="baseline run dir (default runs/<ds>/baseline-0-LightGCN-s<seed>)")
    args = parser.parse_args()

    data = ROOT / "data" / args.dataset
    run = Path(args.run) if args.run else ROOT / "runs" / args.dataset / f"baseline-0-LightGCN-s{args.seed}"
    out = data / "llard" / f"teacher_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(data / "train.csv", dtype=ID_DTYPE, usecols=[USER, ITEM])
    stats = pd.read_csv(data / "item_stats.csv", dtype=ID_DTYPE)
    tail = set(stats.loc[stats["group"] == "tail", ITEM])

    u2k, i2k, user_e, item_e, ckpt = load_teacher(run, args.device)
    n_items = item_e.shape[0]
    k2i = np.empty(n_items, dtype=object)
    for t, k in i2k.items():
        k2i[k] = t
    is_tail = torch.zeros(n_items, dtype=torch.bool, device=args.device)
    is_tail[[i2k[t] for t in tail if t in i2k]] = True
    is_tail[0] = False

    # Everything a candidate must avoid: the user's train items and the held out pairs.
    blocked = pd.concat(
        [train, pd.DataFrame(sorted(heldout_pairs(data)), columns=[USER, ITEM])], ignore_index=True
    )
    blocked = blocked[blocked[USER].isin(u2k) & blocked[ITEM].isin(i2k)]
    blocked_by_user = {
        u: np.array([i2k[i] for i in g]) for u, g in blocked.groupby(USER)[ITEM]
    }
    train_by_user = {u: g.to_numpy() for u, g in train.groupby(USER)[ITEM]}

    # LLaRD preference embeddings (L2-normalised, see llard/gen_relation.py).
    # budget_curve copy: the preference embeddings (prf_k) are not in the shared knowledge
    # files. Without them every candidate gets cos = NaN and item_has_profile = False, so the
    # LLM veto in _consensus.consensus_additions is inactive (teacher-only tail candidates).
    llm = (data / "llard" / "prf_k" / "usr_emb_np.pkl").exists()
    if llm:
        umap = pd.read_csv(data / "llard" / "user_map.csv", dtype=ID_DTYPE).set_index(USER)["uid"]
        imap = pd.read_csv(data / "llard" / "item_map.csv", dtype=ID_DTYPE).set_index(ITEM)["iid"]
        emb_u = pickle.load(open(data / "llard" / "prf_k" / "usr_emb_np.pkl", "rb")).astype(np.float32)
        emb_i = pickle.load(open(data / "llard" / "prf_k" / "itm_emb_np.pkl", "rb")).astype(np.float32)
        # Items whose LLM profile is "None" (no usable text, e.g. most ML-1M movies) all
        # share one embedding, so their cosine carries no information about the item.
        prf = pickle.load(open(data / "llard" / "prf_k" / "itm_prf.pkl", "rb"))
        has_prf = np.array([str(prf[k].get("profile")).strip() not in ("None", "none", "") for k in range(len(emb_i))])
    else:
        print("no LLaRD preference embeddings under data/llard/prf_k: LLM veto inactive", flush=True)

    users = [u for u in train_by_user if u in u2k]
    edge_rows, cand_rows = [], []
    for start in range(0, len(users), args.batch):
        chunk = users[start : start + args.batch]
        ks = torch.tensor([u2k[u] for u in chunk], device=args.device)
        scores = user_e[ks] @ item_e.T  # (b, n_items)
        scores[:, 0] = -torch.inf
        cand = scores.clone()
        cand[:, ~is_tail] = -torch.inf
        for r, u in enumerate(chunk):
            cand[r, torch.as_tensor(blocked_by_user[u], device=args.device)] = -torch.inf
        top_s, top_k = torch.topk(cand, args.n_cands, dim=1)
        top_s, top_k = top_s.cpu().numpy(), top_k.cpu().numpy()
        sc = scores.cpu().numpy()
        for r, u in enumerate(chunk):
            items = train_by_user[u]
            ik = np.array([i2k[i] for i in items])
            s = sc[r, ik]
            pct = pd.Series(s).rank(method="average").to_numpy()
            pct = (pct - 1) / max(len(s) - 1, 1)
            edge_rows.append(pd.DataFrame({USER: u, ITEM: items, "teacher_pct": pct.astype(np.float32)}))

            ok = np.isfinite(top_s[r])
            citems = k2i[top_k[r][ok]]
            if llm:
                ue = emb_u[umap[u]]
                iids = imap.loc[items].to_numpy()
                iids = iids[has_prf[iids]]
                user_cos = emb_i[iids] @ ue if len(iids) else np.array([np.nan])
                ciids = imap.loc[citems].to_numpy()
                ccos = emb_i[ciids] @ ue
                cprf = has_prf[ciids]
                umed = np.float32(np.median(user_cos))
            else:
                ccos = np.full(len(citems), np.nan)
                cprf = np.zeros(len(citems), dtype=bool)
                umed = np.float32(np.nan)
            cand_rows.append(pd.DataFrame({
                USER: u, ITEM: citems, "rank": np.arange(1, ok.sum() + 1),
                "teacher_score": top_s[r][ok].astype(np.float32), "cos": ccos.astype(np.float32),
                "item_has_profile": cprf,
                "user_cos_median": umed,
            }))
        print(f"{min(start + args.batch, len(users))}/{len(users)} users", flush=True)

    edges = pd.concat(edge_rows, ignore_index=True)
    cands = pd.concat(cand_rows, ignore_index=True)
    edges.to_csv(out / "edge_pct.csv", index=False)
    cands.to_csv(out / "tail_cands.csv", index=False)
    info = {
        "dataset": args.dataset, "seed": args.seed, "checkpoint": ckpt, "n_cands": args.n_cands,
        "n_users": len(users), "n_train_edges": len(edges), "n_cands_rows": len(cands),
        "users_missing_in_teacher": len(train_by_user) - len(users),
        "llm_veto": bool(llm),
        "item_profile_none_share": float(1 - has_prf.mean()) if llm else None,
        "cand_share_with_profile": float(cands["item_has_profile"].mean()),
        "cand_share_vetoed": float((cands["item_has_profile"] & (cands["cos"] < cands["user_cos_median"])).mean()),
    }
    (out / "stats.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
