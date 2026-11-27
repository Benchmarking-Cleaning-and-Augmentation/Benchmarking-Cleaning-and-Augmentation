"""The training runs of the head drop experiment as an ordered task list.

One task = one run_grid.py call for a (dataset, method, backbone, seed): the
team pipeline applies the cleaning method, trains the backbone, exports the
top-K and scores it. train_array.sbatch runs the i-th task on one GPU
(``--task_index``); without it, one worker per visible GPU pulls tasks from
the list. Finished tasks are skipped (their topk.csv and results file exist),
so resubmitting continues where the last attempt stopped.

    methods   baseline llard_head_drop head_random_drop   (budget 5 %)
    backbones BPR LightGCN SASRec

    python llard/scripts/run_queue.py --datasets ml1m amazon_video_games --count
    python llard/scripts/run_queue.py --datasets ml1m --seeds 2 3 --dry_run
"""

from __future__ import annotations

import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY_REC = os.environ.get("PY_REC", sys.executable)
NEEDS_KNOWLEDGE = {"llard_head_drop"}


def grid_task(ds, method, backbone, seed, budget):
    tag = "0" if method == "baseline" else f"{budget * 100:g}pct"  # run_grid.budget_tag
    name = f"{ds}:grid:{method}-{backbone}-s{seed}"
    run_dir = ROOT / "runs" / ds / f"{method}-{tag}-{backbone}-s{seed}"
    results = ROOT / "results" / ds / f"grid-{method}-{backbone}-s{seed}.csv"
    cmd = [PY_REC, "run_grid.py", "--data", f"data/{ds}", "--methods", method, "--backbones", backbone,
           "--seeds", str(seed), "--budget_frac", str(budget), "--device", "cuda", "--quiet",
           "--runs", f"runs/{ds}", "--results", str(results)]
    return name, [cmd], [run_dir / "topk.csv", results]


def build_tasks(args) -> list:
    """All tasks, seed first, then BPR/LightGCN before SASRec, then dataset and method order."""
    tasks = []
    for d_rank, ds in enumerate(args.datasets):
        for backbone in args.backbones:
            for seed in args.seeds:
                for m_rank, method in enumerate(args.methods):
                    tier = 1 if backbone == "SASRec" else 0
                    tasks.append(((seed, tier, d_rank, m_rank), grid_task(ds, method, backbone, seed, args.budget)))
    return [t for _, t in sorted(tasks, key=lambda x: x[0])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", default=["baseline", "llard_head_drop", "head_random_drop"])
    parser.add_argument("--backbones", nargs="+", default=["BPR", "LightGCN", "SASRec"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--budget", type=float, default=0.05)
    parser.add_argument("--max_gpus", type=int, default=4, help="hard cap on workers")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--count", action="store_true", help="print the number of tasks and exit")
    parser.add_argument("--todo_indices", action="store_true",
                        help="print the indices of the unfinished tasks as a SLURM --array list and exit")
    parser.add_argument(
        "--task_index", type=int, default=None,
        help="run only the i-th task of the ordered list on the visible GPU "
             "(train_array.sbatch: one SLURM array element per task)",
    )
    args = parser.parse_args()

    tasks = build_tasks(args)
    if args.count:
        print(len(tasks))
        return
    if args.todo_indices:
        print(",".join(str(i) for i, t in enumerate(tasks) if not all(p.exists() for p in t[2])))
        return

    for ds in args.datasets:
        if NEEDS_KNOWLEDGE & set(args.methods) and not (ROOT / "data" / ds / "llard" / "edge_scores.csv").exists():
            raise SystemExit(f"data/{ds}/llard/edge_scores.csv missing: generate the LLaRD knowledge for {ds} first")

    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if g][: args.max_gpus]
    if args.task_index is not None:
        tasks = [tasks[args.task_index]]
        gpus = gpus[:1]
    todo = [t for t in tasks if not all(p.exists() for p in t[2])]
    print(f"{len(tasks)} tasks, {len(tasks) - len(todo)} already done, {len(todo)} to run on GPUs {gpus}")
    if args.dry_run:
        for name, cmds, _ in todo:
            print(name, "::", " && ".join(" ".join(c[1:]) for c in cmds))
        return

    # A job requeued while it wrote topk.csv leaves a cut file, and run_grid.py
    # then skips the run without scoring it. topk.csv without its results file
    # means exactly that, so set the file aside (not deleted) and train again.
    for _, _, (topk, results) in todo:
        if topk.exists() and not results.exists():
            aside = topk.with_name(f"topk.partial-{time.strftime('%Y%m%d_%H%M%S')}.csv")
            topk.rename(aside)
            print(f"{topk} has no results file, moved to {aside.name} and training again", flush=True)

    logs = ROOT / "logs" / "llard" / "queue"
    logs.mkdir(parents=True, exist_ok=True)
    work: queue.Queue = queue.Queue()
    for t in todo:
        work.put(t)
    failed, lock = [], threading.Lock()

    # Split the job's CPUs between the workers so faiss / numba / torch threads
    # of parallel runs do not oversubscribe the allocation.
    n_cpu = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
    threads_each = str(max(1, n_cpu // len(gpus)))

    def worker(gpu: str) -> None:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": threads_each,
               "MKL_NUM_THREADS": threads_each, "NUMBA_NUM_THREADS": threads_each}
        while True:
            try:
                name, cmds, _ = work.get_nowait()
            except queue.Empty:
                return
            log = logs / (name.replace(":", "__") + ".log")
            t0 = time.time()
            print(f"[gpu {gpu}] start {name}", flush=True)
            ok = True
            with open(log, "a") as handle:
                for cmd in cmds:
                    if subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode:
                        ok = False
                        break
            print(f"[gpu {gpu}] {'done' if ok else 'FAILED'} {name} in {(time.time() - t0) / 60:.1f} min (log {log})", flush=True)
            if not ok:
                with lock:
                    failed.append(name)

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if failed:
        print("\nfailed tasks:\n  " + "\n  ".join(failed) + "\nResubmit the same job to retry them.")
        sys.exit(1)
    print("all tasks finished")


if __name__ == "__main__":
    main()
