"""Check a fresh environment against the recorded reference run.

Every machine that joins the project should pass this before its numbers are
trusted. Two different stacks that both "work" can still disagree, and the
difference is far easier to find now than after it has been averaged into a
results table.

The check has two levels, and the first one is the one to run first.

**Data level.** Compares ``data/<dataset>/meta.json`` against the recorded
dataset statistics. It needs no GPU and finishes instantly, so a mismatched
preprocessing step is caught in seconds rather than after an hour of training.
If this fails, nothing downstream can match, and the cause is in the raw file or
in the arguments passed to prepare_data.py.

**Results level.** Compares the rows in ``results/results.csv`` against the
recorded metrics, matched on backbone and method at seed 1. Runs that are not in
the reference are ignored, so this works on a partially finished grid.

Usage::

    # right after prepare_data.py, before training anything
    python check_reference.py --data data/ml1m --data_only

    # once some runs have been scored
    python check_reference.py --data data/ml1m --results results/results.csv

On an identical stack the metrics should match to the fourth decimal. Different
GPUs, driver versions or library builds can move the last digit or two, so a
tolerance is allowed and the gap is always printed. A metric outside tolerance
is a real difference worth tracking down, not a rounding artefact.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_REFERENCE = ROOT / "reference" / "ml1m_seed1.json"

# Relative tolerance per metric. ARP is an absolute interaction count in the
# thousands, so the same relative slack is a looser absolute one; that is
# intended, since it is the least sensitive of the metrics to a ranking tie.
TOLERANCE = 0.02


def check_meta(reference: dict, data_dir: Path) -> list[str]:
    """Compare the prepared dataset against the recorded statistics."""
    failures = []
    meta_path = data_dir / "meta.json"
    if not meta_path.exists():
        return [f"{meta_path} not found. Run prepare_data.py first."]

    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    print("dataset")
    for key, expected in reference["meta"].items():
        actual = meta.get(key)
        ok = actual == expected
        mark = "ok  " if ok else "FAIL"
        print(f"  [{mark}] {key:<30} expected {expected:>10}   got {actual!s:>10}")
        if not ok:
            failures.append(f"meta.{key}: expected {expected}, got {actual}")

    print("\nprepare_data arguments")
    for key, expected in reference["prepare_data_args"].items():
        actual = meta.get(key)
        ok = actual == expected
        mark = "ok  " if ok else "WARN"
        print(f"  [{mark}] {key:<30} expected {expected!s:>10}   got {actual!s:>10}")
        if not ok:
            failures.append(
                f"prepare_data was run with {key}={actual}, reference used {expected}"
            )
    return failures


def check_results(reference: dict, results_path: Path, tolerance: float) -> list[str]:
    """Compare scored runs against the recorded metrics."""
    failures = []
    if not results_path.exists():
        print(f"\n{results_path} not found, skipping the results check.")
        return failures

    table = pd.read_csv(results_path)
    needed = {"backbone", "method", "seed"}
    if not needed.issubset(table.columns):
        return [f"{results_path} is missing column(s) {sorted(needed - set(table.columns))}"]

    seed = reference["seed"]
    rows = table[table["seed"] == seed]

    # A note set when the recorded metrics are known not to be reproducible by
    # the current code, which happens whenever a bug in the training or export
    # path is fixed. Printing it here is what stops someone spending a day
    # hunting an environment difference that is actually a code change.
    note = reference.get("metrics_note")
    if note:
        print("\n" + "!" * 70)
        for line in note if isinstance(note, list) else [note]:
            print(line)
        print("!" * 70)

    print(f"\nmetrics (seed {seed}, tolerance {tolerance:.0%})")
    matched = 0
    for key, expected_metrics in reference["runs"].items():
        backbone, method = key.split("/")
        subset = rows[(rows["backbone"] == backbone) & (rows["method"] == method)]
        if subset.empty:
            print(f"  [ -- ] {key:<24} not run yet")
            continue
        matched += 1
        row = subset.iloc[-1]
        for metric, expected in expected_metrics.items():
            actual = row.get(metric)
            if actual is None or pd.isna(actual):
                failures.append(f"{key}: {metric} missing from results")
                print(f"  [FAIL] {key:<24} {metric:<16} missing")
                continue
            gap = abs(actual - expected) / max(abs(expected), 1e-12)
            ok = gap <= tolerance
            mark = "ok  " if ok else "FAIL"
            print(
                f"  [{mark}] {key:<24} {metric:<16} "
                f"expected {expected:>10.4f}   got {actual:>10.4f}   "
                f"gap {gap:>6.2%}"
            )
            if not ok:
                failures.append(
                    f"{key} {metric}: expected {expected:.4f}, got {actual:.4f} "
                    f"({gap:.2%} off)"
                )

    if matched == 0:
        print("  no reference run has been scored yet")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/ml1m")
    parser.add_argument("--results", default="results/results.csv")
    parser.add_argument("--reference", default=str(DEFAULT_REFERENCE))
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    parser.add_argument(
        "--data_only",
        action="store_true",
        help="check the prepared dataset only, before any training",
    )
    args = parser.parse_args()

    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    print(
        f"reference: {reference['dataset']}, seed {reference['seed']}, "
        f"recorded {reference['recorded_on']}\n"
    )

    failures = check_meta(reference, Path(args.data))
    if not args.data_only:
        failures += check_results(reference, Path(args.results), args.tolerance)

    print("\n" + "=" * 70)
    if not failures:
        print("everything matches the reference")
        return

    print(f"{len(failures)} mismatch(es):\n")
    for item in failures:
        print(f"  {item}")
    print(
        "\nWhere to look, in order:\n"
        "  1. The raw file. A different MovieLens release, or a download that\n"
        "     stopped early, changes the interaction count before anything else.\n"
        "  2. The arguments passed to prepare_data.py. They are recorded in\n"
        "     meta.json, so compare that file against the reference directly.\n"
        "  3. Library versions. python -m pytest tests -q will say whether the\n"
        "     metric code itself still behaves, which separates an environment\n"
        "     problem from a code problem.\n"
        "  4. Only if the dataset matches and the metrics do not: the backbone\n"
        "     config, the seed, and whether the GPU differs from the recorded one."
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
