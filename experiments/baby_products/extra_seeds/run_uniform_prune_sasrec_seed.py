"""Baby Products uniform_prune x SASRec with a seed other than 1 (session G extension).

Adapted from session H's run_repeat_add_sasrec_seed.py. Only the method, run names and the
edited-train source differ. The uniform_prune edit stays the seed-1 edit (interventions/uniform_prune-s1).

The shared runner (../run_experiments.py) hard-codes `--seed 1`, run names
ending in `-s1` and one status file, so it cannot start another seed without
colliding with the finished seed-1 result. This script runs the same two
commands the shared runner runs - src/run_backbone.py and then
src/evaluate.py, same config, same data, same K - changing only the seed and
the names, and it never opens or rewrites the seed-1 run, result CSV, log or
training-status.json.

Interpreter: run it with the same python that produced the seed-1 result
(.venv). Run only one training at a time on this machine.

    .venv/bin/python experiments/baby_products/extra_seeds/run_uniform_prune_sasrec_seed.py --seed 2
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = Path(os.environ.get("BABY_EXPERIMENT_DIR", str(ROOT / "runs/baby_products"))).resolve()
DATA = ROOT / "data/amazon_baby_products"
CODE = BASE / "code/method_coserec"
PY = sys.executable
STATE = BASE / "training-status-seed-extension.json"      # separate from training-status.json
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4",
           MPLCONFIGDIR=str(BASE / ".mpl"))


def save(status):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2) + "\n")
    tmp.replace(STATE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.seed == 1:
        ap.error("seed 1 already exists and is produced by ../run_experiments.py --shard G")
    name = f"uniform_prune-5pct-SASRec-s{a.seed}"
    run, result, log = BASE / "runs" / name, BASE / "results" / (name + ".csv"), BASE / "logs" / (name + ".log")
    source = BASE / "interventions/uniform_prune-s1"
    cmd = [PY, str(CODE / "src/run_backbone.py"), "--data", str(DATA), "--run", str(run), "--backbone", "SASRec", "--seed", str(a.seed),
           "--topk", "50", "--config", str(CODE / "config/sasrec.yaml"), "--device", a.device, "--eval_step", "5", "--stopping_step", "4"]
    evaluate = [PY, str(CODE / "src/evaluate.py"), "--data", str(DATA), "--run", str(run), "--results", str(result), "--ks", "10", "20", "50"]
    if a.dry_run:
        print("uniform_prune SASRec seed=%d device=%s" % (a.seed, a.device))
        print(" ".join(cmd))
        print(" ".join(evaluate))
        return
    for p in (BASE / "logs", BASE / "results", run, BASE / ".mpl"):
        p.mkdir(parents=True, exist_ok=True)
    status = json.loads(STATE.read_text()) if STATE.exists() else {"runs": {}}
    entry = status["runs"].setdefault(name, {})
    if result.exists() and (run / "topk.csv").exists() and entry.get("state") == "completed":
        print("ALREADY COMPLETED", name)
        return
    if not (run / "train_edited.csv").exists():
        os.link(source / "train_edited.csv", run / "train_edited.csv")
    if not (run / "manifest.json").exists():
        (run / "manifest.json").write_text((source / "manifest.json").read_text())
    entry.update(state="running", started=time.time(), command=cmd, log=str(log), seed=a.seed,
                 note="G extension: same commands as run_experiments.py --shard G with only the seed changed")
    save(status)
    print("START", name, flush=True)
    with log.open("a") as f:
        p = subprocess.run(cmd, cwd=CODE, env=ENV, stdout=f, stderr=subprocess.STDOUT)
        if p.returncode == 0:
            p = subprocess.run(evaluate, cwd=CODE, env=ENV, stdout=f, stderr=subprocess.STDOUT)
    entry.update(state="completed" if p.returncode == 0 else "failed", exit_code=p.returncode, finished=time.time())
    save(status)
    print(entry["state"].upper(), name, flush=True)


if __name__ == "__main__":
    main()
