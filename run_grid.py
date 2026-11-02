"""Run a whole experiment grid: methods x backbones x seeds, start to finish.

This is what to use on a GPU server, and the only thing that needs to survive
being left alone overnight. It calls the same four scripts the notebook does, in
the same order, and writes to the same results table.

    python run_grid.py --data data/ml1m \
        --methods baseline random_drop repeat_add random_add \
        --backbones BPR LightGCN --seeds 1 2 3 --budget_frac 0.05

Two properties matter for a long run.

**It is resumable.** A run whose ``topk.csv`` already exists is skipped, so if
the session dies at hour four, relaunching the same command picks up where it
stopped. Nothing is recomputed and nothing is duplicated, because the results
table is keyed on the run directory. Pass ``--force`` to redo everything.

**One failure does not stop the grid.** A run that raises is recorded and the
runner moves to the next one. The summary at the end lists what failed, so a bad
hyperparameter in one method does not cost you the other thirty runs.

Method resolution: a name is looked up first among the built-in controls in
``src/intervene.py``, then as ``src/interventions/<name>.py``. So a teammate's
method is used by passing its filename, with no change to this file.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
BUILTIN_METHODS = ("baseline", "random_drop", "random_add", "repeat_add")


def supported_backbones() -> dict:
    """Ask run_backbone.py which backbones exist, rather than repeating the list.

    A second copy of the list here would drift: adding SASRec in one place and
    not the other would either hide it from the grid or let the grid launch a
    backbone that run_backbone.py rejects after the intervention already ran.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_run_backbone_names", SRC / "run_backbone.py"
    )
    module = importlib.util.module_from_spec(spec)
    import sys as _sys

    _sys.path.insert(0, str(SRC))
    try:
        spec.loader.exec_module(module)
    finally:
        _sys.path.remove(str(SRC))
    return dict(module.SUPPORTED)


# --------------------------------------------------------------------------- #

def budget_tag(method: str, budget: int | None, budget_frac: float | None) -> str:
    if method == "baseline":
        return "0"
    if budget_frac is not None:
        return f"{budget_frac * 100:g}pct"
    if budget is not None:
        return str(budget)
    return "0"


def run_name(method: str, backbone: str, seed: int, tag: str) -> str:
    return f"{method}-{tag}-{backbone}-s{seed}"


def resolve_method_script(method: str) -> list[str]:
    """Return the command prefix that applies this method."""
    if method in BUILTIN_METHODS:
        return [sys.executable, str(SRC / "intervene.py"), "--method", method]
    candidate = SRC / "interventions" / f"{method}.py"
    if candidate.exists():
        return [sys.executable, str(candidate)]
    raise SystemExit(
        f"unknown method {method!r}. It is not a built-in control "
        f"({', '.join(BUILTIN_METHODS)}) and {candidate} does not exist."
    )


def shell(cmd: list[str], log: Path | None) -> None:
    """Run a command, streaming to a log file when one is given."""
    if log is None:
        subprocess.run(cmd, check=True, cwd=ROOT)
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n$ {' '.join(cmd)}\n")
        handle.flush()
        subprocess.run(cmd, check=True, cwd=ROOT, stdout=handle, stderr=handle)


def human(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="directory produced by prepare_data.py")
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--backbones", nargs="+", default=["BPR"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--budget_frac", type=float, default=None)
    parser.add_argument("--runs", default="runs", help="where run directories go")
    parser.add_argument("--logs", default="logs", help="where per-run logs go (--quiet)")
    parser.add_argument("--eval_step", type=int, default=None, help="passed to run_backbone.py")
    parser.add_argument("--stopping_step", type=int, default=None, help="passed to run_backbone.py")
    parser.add_argument(
        "--work_dir",
        default=None,
        help="where to stage RecBole's atomic files, instead of inside each run "
        "directory. Point this at fast local disk when --runs is on a network "
        "or Drive mount: the atomic files are the largest and most "
        "write-heavy thing in a run (a SASRec sequence file on MovieLens-1M is "
        "about 160MB) and nothing reads them back afterwards.",
    )
    parser.add_argument("--results", default="results/results.csv")
    parser.add_argument("--configs", default="config", help="directory of backbone yaml files")
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--ks", type=int, nargs="+", default=[10, 20, 50])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true", help="redo runs that already finished")
    parser.add_argument("--dry_run", action="store_true", help="print the plan and stop")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="send each run's output to logs/<run>.log instead of the terminal",
    )
    args = parser.parse_args()

    # Without a budget, resolve_budget returns 0 and every method applies no
    # edits at all, producing a run that is identical to the baseline while
    # being labelled with the method's name. That failure is silent and would
    # only be noticed when the results table shows a method with no effect, so
    # it is rejected up front.
    editing = [m for m in args.methods if m != "baseline"]
    if editing and args.budget is None and args.budget_frac is None:
        raise SystemExit(
            f"no edit budget given, but {', '.join(editing)} "
            f"{'needs' if len(editing) == 1 else 'need'} one. "
            f"Pass --budget_frac 0.05 or --budget 39986. Without it every "
            f"method would edit nothing and silently reproduce the baseline."
        )

    # Every method and backbone is resolved before anything runs. A name that
    # does not exist would otherwise stop the grid partway through, after hours
    # of work on the runs that came before it.
    for method in args.methods:
        resolve_method_script(method)

    backbones = supported_backbones()
    unknown = [b for b in args.backbones if b not in backbones]
    if unknown:
        raise SystemExit(
            f"unknown backbone(s) {', '.join(unknown)}. "
            f"run_backbone.py offers {', '.join(sorted(backbones))}."
        )

    # Paths are made absolute because each stage is launched with cwd set to the
    # repository root. A relative --data or --results given from some other
    # directory would otherwise be resolved against two different places.
    args.data = str(Path(args.data).resolve())
    args.results = str(Path(args.results).resolve())
    runs_root = Path(args.runs).resolve()
    logs_root = ROOT / args.logs

    # The config directory is resolved against the repository, not the caller's
    # working directory. Checked relative to the caller, `config/bpr.yaml` would
    # simply not be found when the grid is launched from anywhere else, --config
    # would be left off, and every run would train on RecBole's defaults while
    # the yaml sat there looking authoritative. Nothing would raise; the paper
    # would just report hyperparameters the runs never used.
    configs_root = Path(args.configs)
    if not configs_root.is_absolute():
        configs_root = ROOT / configs_root

    missing = [
        b for b in args.backbones if not (configs_root / f"{b.lower()}.yaml").exists()
    ]
    if missing:
        raise SystemExit(
            f"no frozen configuration for {', '.join(missing)} in {configs_root}. "
            f"Every backbone needs its yaml, or 'only the data edit changed' "
            f"stops being true: that run would use RecBole's defaults while the "
            f"others use pinned ones."
        )

    plan = [
        (method, backbone, seed)
        for method in args.methods
        for backbone in args.backbones
        for seed in args.seeds
    ]

    def is_done(method: str, backbone: str, seed: int) -> bool:
        tag = budget_tag(method, args.budget, args.budget_frac)
        return (runs_root / run_name(method, backbone, seed, tag) / "topk.csv").exists()

    print(f"{len(plan)} run(s) planned\n")
    for method, backbone, seed in plan:
        tag = budget_tag(method, args.budget, args.budget_frac)
        name = run_name(method, backbone, seed, tag)
        mark = "skip" if is_done(method, backbone, seed) and not args.force else "run "
        print(f"  [{mark}] {name}")
    print()

    if args.dry_run:
        return

    started = time.time()
    completed, skipped, failed = [], [], []

    for index, (method, backbone, seed) in enumerate(plan, start=1):
        tag = budget_tag(method, args.budget, args.budget_frac)
        name = run_name(method, backbone, seed, tag)
        run_dir = runs_root / name
        log = logs_root / f"{name}.log" if args.quiet else None

        if (run_dir / "topk.csv").exists() and not args.force:
            skipped.append(name)
            print(f"[{index}/{len(plan)}] {name}: already done, skipping")
            continue

        # The estimate counts only the runs that will actually be executed, so
        # a grid that is mostly resumed does not report hours of work that is
        # already finished.
        eta = ""
        if completed:
            per_run = (time.time() - started) / len(completed)
            todo = sum(
                1
                for m, b, s in plan[index - 1 :]
                if args.force or not is_done(m, b, s)
            )
            eta = f", eta {human(per_run * todo)}"
        print(f"[{index}/{len(plan)}] {name}{eta}")

        run_started = time.time()
        try:
            # 1. intervention. Always redone rather than reused: training has to
            #    restart anyway when the run is incomplete, so reusing a stale
            #    train_edited.csv saves seconds while risking that a method whose
            #    code changed is silently evaluated on its old output.
            cmd = resolve_method_script(method) + [
                "--data", args.data,
                "--out", str(run_dir),
                "--seed", str(seed),
            ]
            if method != "baseline":
                if args.budget_frac is not None:
                    cmd += ["--budget_frac", str(args.budget_frac)]
                elif args.budget is not None:
                    cmd += ["--budget", str(args.budget)]
            shell(cmd, log)

            # 2. training and top-K export
            cmd = [
                sys.executable, str(SRC / "run_backbone.py"),
                "--data", args.data,
                "--run", str(run_dir),
                "--backbone", backbone,
                "--seed", str(seed),
                "--topk", str(args.topk),
                "--device", args.device,
                "--config", str(configs_root / f"{backbone.lower()}.yaml"),
            ]
            # One staging directory per run, not one shared: two runs would
            # otherwise write the same bench.train.inter and whichever started
            # second would train on the other's data.
            for flag in ("eval_step", "stopping_step"):
                if getattr(args, flag) is not None:
                    cmd += [f"--{flag}", str(getattr(args, flag))]
            if args.work_dir:
                cmd += ["--work_dir", str(Path(args.work_dir).resolve() / name)]
            shell(cmd, log)

            # 3. scoring
            cmd = [
                sys.executable, str(SRC / "evaluate.py"),
                "--data", args.data,
                "--run", str(run_dir),
                "--results", args.results,
                "--ks", *[str(k) for k in args.ks],
            ]
            shell(cmd, log)

        except subprocess.CalledProcessError as error:
            failed.append((name, error.returncode))
            where = f" (see {log})" if log else ""
            print(f"    FAILED with exit code {error.returncode}{where}, continuing\n")
            continue

        completed.append(name)
        print(f"    done in {human(time.time() - run_started)}\n")

    print("=" * 70)
    print(
        f"{len(completed)} completed, {len(skipped)} skipped, {len(failed)} failed "
        f"in {human(time.time() - started)}"
    )
    if failed:
        print("\nfailed runs:")
        for name, code in failed:
            print(f"  {name} (exit {code})")
        print(
            "\nRerun the same command once fixed. Completed runs are skipped, so "
            "only the failures are retried."
        )
    print(f"\nresults table: {Path(args.results).resolve()}")

    summary = {
        "completed": completed,
        "skipped": skipped,
        "failed": [{"run": n, "exit_code": c} for n, c in failed],
        "seconds": round(time.time() - started, 1),
    }
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    (Path(args.results).parent / "last_grid.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
