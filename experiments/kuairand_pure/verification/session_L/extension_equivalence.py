"""Does extension_L/run_seed.py change anything except the seed label?

Compares a `run_seed.py --seed 1 --smoke` run with the earlier
`train.py --model SASRec --smoke` run (same data, same code, same allocator).
Seed 1 leaves the seed untouched, so the two must agree on every number and
file; only the manifest's extension note and the lock columns may differ.

    python experiments/kuairand_pure/verification/session_L/extension_equivalence.py \
        --reference runs/kuairand_pure/verification_L/smoke_SASRec_jemalloc \
        --extension runs/kuairand_pure/pure-v1/extension_smoke/baseline-SASRec-s1 \
        --out experiments/kuairand_pure/verification/session_L/extension_equivalence.json
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

checks = []


def rec(name, ok, ev=None):
    checks.append({"check": name, "pass": bool(ok), "evidence": ev})
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -> {ev}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--extension", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    r, e = a.reference, a.extension
    ma, mb = json.loads((r / "manifest.json").read_text()), json.loads((e / "manifest.json").read_text())
    ea, eb = pd.read_csv(r / "epochs.csv"), pd.read_csv(e / "epochs.csv")
    rec("per-epoch loss and validation GAUC identical", (ea.loss == eb.loss).all() and (ea.valid_gauc == eb.valid_gauc).all(),
        {"reference": ea.valid_gauc.tolist(), "extension": eb.valid_gauc.tolist()})
    for f in ["standard_valid-scores.csv.gz", "standard_test-scores.csv.gz", "random_test-scores.csv.gz", "top50.csv.gz"]:
        rec(f"{f} identical", pd.read_csv(r / f).equals(pd.read_csv(e / f)))
    rec("checkpoint SHA-256 identical", ma["checkpoint_sha256"] == mb["checkpoint_sha256"], [ma["checkpoint_sha256"], mb["checkpoint_sha256"]])
    ja, jb = json.loads((r / "metrics.json").read_text()), json.loads((e / "metrics.json").read_text())
    rec("metrics.json identical", ja == jb)
    ca, cb = pd.read_csv(r / "metrics.csv"), pd.read_csv(e / "metrics.csv")
    cols = ["eval_source", "metric", "K", "value", "support", "seed"]
    rec("metrics.csv value columns identical (lock columns excluded)", ca[cols].equals(cb[cols]), {"rows": [len(ca), len(cb)]})
    rec("seed label is 1 in manifest, metrics.csv and resolved_config",
        mb["seed"] == 1 and set(cb.seed) == {1} and json.loads((e / "resolved_config.json").read_text())["seed"] == 1, mb["seed"])
    rec("extension note present in the manifest", "extension" in mb, mb.get("extension"))
    out = {"passed": all(c["pass"] for c in checks), "n_checks": len(checks), "checks": checks,
           "reference": str(r), "extension": str(e)}
    a.out.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str) + "\n")
    print(f"{sum(c['pass'] for c in checks)}/{len(checks)} pass -> {a.out}")
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
