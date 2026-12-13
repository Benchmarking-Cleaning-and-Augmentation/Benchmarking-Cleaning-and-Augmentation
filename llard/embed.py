"""Encode the preference knowledge F_u, F_i with Qwen3-Embedding-8B.

F = profile || keywords (common.knowledge_text). Both sides are treated as
documents, so no query instruction is prepended. Pooling is last-token and the
vectors are L2-normalised, as in the model card.

LLaRD does not fix the embedding width: its MLP takes ``user_prf.shape[1]`` as
input size (LLaRD.py, ``self.mlp``). The native 4096 dimensions are therefore
kept; the original release used 1536-d OpenAI ada-002 vectors.

Run with the GPU(s) free (no LLM server running). The texts are split into one
shard per visible GPU (at most 2), each encoded by its own vLLM process, then merged:

    python llard/embed.py --dataset ml1m              # up to 2 visible GPUs
    python llard/embed.py --dataset ml1m --num_gpus 1
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import EMBED_MODEL, kdir, knowledge_text, pload, pstore, write_json  # noqa: E402


def worker(args) -> None:
    from vllm import LLM
    from vllm.config import PoolerConfig

    texts = json.loads(Path(args.shard_in).read_text(encoding="utf-8"))
    llm = LLM(model=args.model, runner="pooling", max_model_len=args.max_len,
              pooler_config=PoolerConfig(seq_pooling_type="LAST"), seed=0)
    outputs = llm.embed(texts, use_tqdm=True)
    vecs = np.asarray([o.outputs.embedding for o in outputs], dtype=np.float32)
    tmp = args.shard_out + ".tmp.npy"
    np.save(tmp, vecs)
    os.replace(tmp, args.shard_out)
    # vLLM 0.32's engine teardown aborts the interpreter at exit ("Fatal Python
    # error: PyEval_SaveThread") after the work is done. The shard is on disk,
    # so leave without running the finalizers.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset")
    parser.add_argument("--model", default=EMBED_MODEL)
    parser.add_argument("--num_gpus", type=int, default=None)
    parser.add_argument("--max_len", type=int, default=8192)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--shard_in", help=argparse.SUPPRESS)
    parser.add_argument("--shard_out", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return

    out = kdir(args.dataset) / "prf_k"
    usr, itm = pload(out / "usr_prf.pkl"), pload(out / "itm_prf.pkl")
    user_ids, item_ids = sorted(usr), sorted(itm)
    # The pickles are indexed by row = id, so ids must be exactly 0..n-1.
    if user_ids != list(range(len(user_ids))) or item_ids != list(range(len(item_ids))):
        raise SystemExit("usr_prf/itm_prf ids are not 0..n-1; run gen_preference.py export without --limit")
    texts = [knowledge_text(usr[u]) for u in user_ids] + [knowledge_text(itm[i]) for i in item_ids]

    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if g]
    gpus = gpus[: min(args.num_gpus or 2, 2)]  # LLaRD never uses more than 2 GPUs
    tmp = out / "_embed_shards"
    tmp.mkdir(parents=True, exist_ok=True)
    bounds = np.linspace(0, len(texts), len(gpus) + 1).astype(int)
    t0 = time.time()
    procs = []
    for k, gpu in enumerate(gpus):
        shard_in, shard_out = tmp / f"in_{k}.json", tmp / f"out_{k}.npy"
        if shard_out.exists():
            continue  # resumable per shard
        shard_in.write_text(json.dumps(texts[bounds[k]:bounds[k + 1]], ensure_ascii=False), encoding="utf-8")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        cmd = [sys.executable, __file__, "--worker", "--model", args.model, "--max_len", str(args.max_len),
               "--shard_in", str(shard_in), "--shard_out", str(shard_out)]
        # Own process group per worker, so its vLLM EngineCore children can be
        # killed with it (see below).
        procs.append(subprocess.Popen(cmd, env=env, start_new_session=True))
    for p in procs:
        p.wait()
        # The worker leaves with os._exit, which skips vLLM's shutdown; its
        # EngineCore child would otherwise survive holding ~70 GB of GPU memory
        # and the LLM servers started next could not allocate theirs.
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    # Success is judged by the shard files, not exit codes (see worker).
    missing = [k for k in range(len(gpus)) if not (tmp / f"out_{k}.npy").exists()]
    if missing:
        raise SystemExit(f"embedding shard(s) {missing} missing; rerun to resume them")

    vecs = np.concatenate([np.load(tmp / f"out_{k}.npy") for k in range(len(gpus))])
    if len(vecs) != len(texts):
        raise SystemExit(f"got {len(vecs)} vectors for {len(texts)} texts; delete {tmp} and rerun")
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-12)
    n_users = len(user_ids)
    pstore(vecs[:n_users], out / "usr_emb_np.pkl")
    pstore(vecs[n_users:], out / "itm_emb_np.pkl")
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()

    report = {"model": args.model, "dim": int(vecs.shape[1]), "n_users": n_users, "n_items": len(item_ids),
              "pooling": "last-token", "normalized": True, "query_instruction": None,
              "matryoshka_truncation": None, "n_gpus": len(gpus), "wall_seconds": round(time.time() - t0, 1)}
    write_json(report, kdir(args.dataset) / "stats" / "embed.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
