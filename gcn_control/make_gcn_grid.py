"""Grid for the "collaborative view alone" control (esther, 2026-12-03).

Question: does the LLM condition in bonwoo's consensus removal contribute anything, or does removing the
head interactions the teacher LightGCN ranks low do the same? For each dataset and seed, build

    gcn_drop / gcn_swap            removal without the LLaRD tier condition, at the removal COUNT of the
                                   consensus run (ml1m 3.788 %, baby 3.801 % = the consensus cap; vg, cds 5 %)
    consensus_drop / consensus_swap  the same budgets with the LLM condition (seed 1 already exists from
                                   the budget curve; seeds 2 and 3 are built here)

plus Baby at 2.5 % (where the consensus swap had its best accuracy). Jobs are written in priority order:
drop pairs first (the core question), swap pairs second, Baby 2.5 % last.

    BC_ROOT=../repo-coserec ../.recsys/bin/python make_gcn_grid.py --seeds 1 [--jobs gcn_jobs_s1.txt]
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BC_ROOT", HERE.parent / "repo-coserec"))
PY = sys.executable

MATCHED = {  # budget_frac giving the consensus removal count of seed 1 (consensus itself is capped there)
    "ml1m": (0.03788, 0.05, ""),
    "amazon_video_games": (0.05, 0.05, "--eval_step 5 --stopping_step 4"),
    "amazon_baby_products": (0.03801, 0.05, "--eval_step 5 --stopping_step 4"),
    "amazon_cds_and_vinyl": (0.05, 0.05, "--eval_step 5 --stopping_step 4"),
}
EXTRA_BABY_25 = 0.025


def fmt(x):
    return f"{x:g}"


def build(ds, method, budget, seed):
    run = f"bc_{ds}-{method}-b{fmt(budget)}-r1-s{seed}"
    out = ROOT / "runs" / run
    if not (out / "manifest.json").exists():
        cmd = [PY, str(HERE / "interventions" / f"{method}.py"), "--data", str(ROOT / "data" / ds), "--out", str(out),
               "--budget_frac", str(budget), "--seed", str(seed)]
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if r.returncode:
            raise SystemExit(f"{run}: {r.stderr[-800:]}")
    m = json.loads((out / "manifest.json").read_text())
    print(f"{run:62s} removed={m.get('consensus_removed'):>6} added={m.get('consensus_added'):>6} train_after={m['n_train_after']}", flush=True)
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--jobs", default=None)
    a = ap.parse_args()
    tiers = {0: [], 1: [], 2: []}
    for seed in a.seeds:
        for ds, (b_gcn, b_cons, extra) in MATCHED.items():
            for tier, mode in ((0, "drop"), (1, "swap")):
                for method, budget in ((f"gcn_{mode}", b_gcn), (f"consensus_{mode}", b_cons)):
                    run = build(ds, method, budget, seed)
                    if not (ROOT / "runs" / run / "topk.csv").exists():
                        tiers[tier].append(f"{ds} {run} --seed {seed} {extra}".rstrip())
        ds = "amazon_baby_products"
        for mode in ("drop", "swap"):
            for method in (f"gcn_{mode}", f"consensus_{mode}"):
                run = build(ds, method, EXTRA_BABY_25, seed)
                if not (ROOT / "runs" / run / "topk.csv").exists():
                    tiers[2].append(f"{ds} {run} --seed {seed} {MATCHED[ds][2]}")
    lines = tiers[0] + tiers[1] + tiers[2]
    jobs = Path(a.jobs or HERE / f"gcn_jobs_s{'_'.join(map(str, a.seeds))}.txt")
    jobs.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} training jobs -> {jobs} (drop {len(tiers[0])}, swap {len(tiers[1])}, baby2.5 {len(tiers[2])})")


if __name__ == "__main__":
    main()
