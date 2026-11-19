"""Session I extension: Pure random_add x SASRec with a seed other than 1.

pure-v1 and its protocol lock allow seed 1 only, and the queue, config, edit
manifests and audit code hard-code it. This runner is NOT part of the locked
18 runs. It changes nothing in the locked files: it verifies the same ready
lock (so code, inputs, packages and review are exactly the locked ones), then
calls A's train.execute() unchanged with only the training seed replaced.

execute() writes the literal seed=1 into the manifest and metric rows, so the
three places that label a seed are relabelled in memory before they are
written (resolved_config seed, manifest seed, metrics.csv seed column).
Training uses resume_fit.fit_resumable, a bit-identical twin of A's fit that saves
its state after every epoch, so a restarted run continues instead of starting over.
`--seed 1 --smoke` is the equivalence test: its outputs must be bit-identical
to `train.py --smoke` apart from nothing at all, because seed 1 is unchanged.

Results go to runs/kuairand_pure/pure-v1/extension/ and, for the small files,
experiments/kuairand_pure/results/extension_I_seed<N>/ - the extension_<session>_seed<N>
name every session uses for seed repeats, never session_*, so the 18-run audit
never picks them up.

    python experiments/kuairand_pure/extension_I/run_seed.py --seed 2
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

PURE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PURE))

import protocol_lock  # noqa: E402
import resume_fit  # noqa: E402  (extension_I/resume_fit.py, next to this file)
import train  # noqa: E402
from common import DATA, RUNTIME, save_json, sha  # noqa: E402
from run_experiments import cgroup_value  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true", help="2 epochs into a throwaway directory; for the seed-1 equivalence test")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.seed == 1 and not a.smoke:
        ap.error("seed 1 is the locked run; use run_experiments.py --shard I")

    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME / ".machine-queue.lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another Pure queue is running on this machine")
        handle.write(str(os.getpid()))
        handle.flush()

        lock_path = PURE / "protocol-lock.json"
        lock = protocol_lock.verify(lock_path)       # ready=true, same code/inputs/packages/review as the locked runs
        name = f"random_add-SASRec-s{a.seed}"
        run = RUNTIME / ("extension_smoke" if a.smoke else "extension") / name
        result_dir = PURE / "results" / f"extension_I_seed{a.seed}"
        seed = a.seed
        note = ("I extension run: not one of the 18 locked pure-v1 runs. Same locked code, inputs and config except "
                "the training seed; relabelled from train.execute()'s literal seed=1.")

        orig_config, orig_save, orig_flatten = train.resolved_config, train.save_json, train.flatten_metrics
        train.resolved_config = lambda model, device="cpu": {**orig_config(model, device), "seed": seed}

        def save_json_labelled(path, value):
            if isinstance(value, dict) and value.get("dataset") == "KuaiRand-Pure":
                value = dict(value, seed=seed, extension=note)
            return orig_save(path, value)

        def flatten_labelled(metrics, identity):
            frame = orig_flatten(metrics, identity)
            frame["seed"] = seed
            return frame

        train.save_json, train.flatten_metrics = save_json_labelled, flatten_labelled
        # Resumable training: bit-identical to A's fit (verification/session_L/resume_equivalence.json), but a container
        # restart now costs at most the epoch in progress. If run/resume.pt exists the run continues from it.
        train.fit = resume_fit.fit_resumable

        identity = {"lock_sha256": sha(lock_path), "locked_code_commit": lock["code_commit"], "inputs_signature": lock["inputs_signature"],
                    "seed_requested": seed}
        if not a.smoke:
            result_dir.mkdir(parents=True, exist_ok=True)
            save_json(result_dir / "environment.json", {
                "python": sys.version, "platform": platform.platform(),
                "cpu_max": cgroup_value("/sys/fs/cgroup/cpu.max"),
                "cpu_cfs_quota_period_v1": [cgroup_value("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), cgroup_value("/sys/fs/cgroup/cpu/cpu.cfs_period_us")],
                "cpu_affinity": len(os.sched_getaffinity(0)),
                "memory_max": cgroup_value("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
                "device": a.device, "threads": 4,
                "allocator_env": {k: os.environ.get(k) for k in ["LD_PRELOAD", "MALLOC_CONF", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]}})
        logpath = (result_dir / f"{name}.log.txt") if not a.smoke else (RUNTIME / f"{name}.smoke.log.txt")
        logpath.parent.mkdir(parents=True, exist_ok=True)
        print("START", name, "smoke=" + str(a.smoke), flush=True)
        status_path = None if a.smoke else result_dir / f"{name}.manifest.json"
        with logpath.open("a", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            manifest = train.execute("SASRec", "random_add", DATA, RUNTIME / "edits", run, a.device, a.smoke, identity, status_path)
        if not a.smoke:
            for filename in ["manifest.json", "metrics.json", "metrics.csv", "epochs.csv", "resolved_config.json"]:
                shutil.copyfile(run / filename, result_dir / f"{name}.{filename}")
            events = run / "resume_events.jsonl"
            if events.exists():
                shutil.copyfile(events, result_dir / f"{name}.resume_events.jsonl")
            save_json(result_dir / "status.json", {"session": "I", "seed": seed, "extension": note, "state": manifest["state"],
                                                    "runs": {name: manifest}})
        print("COMPLETED", name, "seed=" + str(manifest["seed"]), "best_epoch=" + str(manifest["best_epoch"]), flush=True)


if __name__ == "__main__":
    main()
