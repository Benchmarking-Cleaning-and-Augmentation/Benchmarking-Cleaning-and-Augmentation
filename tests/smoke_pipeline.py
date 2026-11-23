"""End to end smoke test on synthetic data, with no GPU and no RecBole.

It generates a small MovieLens shaped file with a deliberately skewed item
popularity distribution, then runs prepare_data, intervene, a stand-in ranker,
and evaluate. The point is to prove the file contracts line up and that the
reported metrics move in the direction the design predicts, not to produce
meaningful numbers.

The stand-in ranker has two modes:

    popular   always recommends the globally most popular items
    random    recommends uniformly at random

A correct harness must report high ARP and high Gini with low Coverage for the
popular ranker, and the opposite for the random one. If that ordering ever
flips, something in the metric code is wrong.

Run with:  python tests/smoke_pipeline.py      (from the repository root)
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

USER = "user_id"
ITEM = "item_id"

# Item and user ids are tokens, not numbers. Reading them as strings keeps
# leading zeros (Amazon ASINs such as 0205616461 have them) and guarantees
# that every file in the pipeline agrees on how an id compares.
ID_DTYPE = {"user_id": str, "item_id": str}


def generate_raw(path: Path, n_users=400, n_items=300, seed=0) -> None:
    """Write a synthetic ratings.dat with a power law over items."""
    rng = np.random.default_rng(seed)
    weights = 1.0 / np.arange(1, n_items + 1) ** 0.8
    weights = weights / weights.sum()

    rows = []
    timestamp = 1_000_000
    for user in range(1, n_users + 1):
        n = int(rng.integers(12, 40))
        items = rng.choice(n_items, size=n, replace=False, p=weights / weights.sum())
        for item in items:
            timestamp += 1
            rows.append((user, int(item) + 1, int(rng.integers(1, 6)), timestamp))

    with path.open("w", encoding="utf-8") as handle:
        for user, item, rating, ts in rows:
            handle.write(f"{user}::{item}::{rating}::{ts}\n")


def fake_ranker(data_dir: Path, run_dir: Path, mode: str, k=50, seed=0) -> None:
    """Produce topk.csv without training anything."""
    rng = np.random.default_rng(seed)
    stats = pd.read_csv(data_dir / "item_stats.csv", dtype=ID_DTYPE)
    train = pd.read_csv(run_dir / "train_edited.csv", dtype=ID_DTYPE)
    test = pd.read_csv(data_dir / "test.csv", dtype=ID_DTYPE)

    users = sorted(test[USER].unique().tolist())
    seen = train.groupby(USER)[ITEM].apply(set).to_dict()
    universe = stats[ITEM].to_numpy()

    if mode == "popular":
        ordered = stats.sort_values("pop_rank")[ITEM].to_numpy()

    records = []
    for user in users:
        already = seen.get(user, set())
        if mode == "popular":
            picks = [i for i in ordered if i not in already][:k]
        else:
            shuffled = rng.permutation(universe)
            picks = [i for i in shuffled if i not in already][:k]
        for rank, item in enumerate(picks, start=1):
            records.append((user, rank, item))

    pd.DataFrame(records, columns=[USER, "rank", ITEM]).to_csv(
        run_dir / "topk.csv", index=False
    )


def run(cmd: list[str]) -> str:
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        raise SystemExit(f"command failed: {' '.join(cmd)}")
    return result.stdout


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw = tmp / "ratings.dat"
        data_dir = tmp / "data"
        generate_raw(raw)

        print("=" * 72)
        print("1. prepare_data")
        print("=" * 72)
        out = run(
            [
                sys.executable, str(SRC / "prepare_data.py"),
                "--raw", str(raw),
                "--out", str(data_dir),
                "--k_core", "5",
                "--partition", "two",
            ]
        )
        print(out)

        meta = json.loads((data_dir / "meta.json").read_text())
        stats = pd.read_csv(data_dir / "item_stats.csv", dtype=ID_DTYPE)
        assert meta["n_items"] == len(stats), "universe size must match item_stats rows"
        assert meta["n_items_head"] + meta["n_items_tail"] == meta["n_items"]
        head = stats[stats["group"] == "head"]["train_count"]
        tail = stats[stats["group"] == "tail"]["train_count"]
        assert head.min() >= tail.max(), "head items must be at least as popular as tail"
        print("  checks passed: universe, partition sizes, popularity ordering\n")

        print("=" * 72)
        print("2. intervene  (baseline, random_drop, repeat_add, random_add)")
        print("=" * 72)
        n_train = meta["n_train"]
        budget = max(1, int(n_train * 0.05))
        runs = {}
        for method in ("baseline", "random_drop", "repeat_add", "random_add"):
            run_dir = tmp / "runs" / f"{method}_seed1"
            argv = [
                sys.executable, str(SRC / "intervene.py"),
                "--data", str(data_dir),
                "--method", method,
                "--out", str(run_dir),
                "--seed", "1",
            ]
            if method != "baseline":
                argv += ["--budget", str(budget)]
            run(argv)
            manifest = json.loads((run_dir / "manifest.json").read_text())
            runs[method] = run_dir
            print(
                f"  {method:<12} before={manifest['n_train_before']:>6} "
                f"after={manifest['n_train_after']:>6} "
                f"edits={manifest['n_edits_actual']:>5} "
                f"direction={manifest['direction']}"
            )

            # The budget must be honoured, and only the training file may change.
            if method == "baseline":
                assert manifest["n_edits_actual"] == 0
            else:
                assert manifest["n_edits_actual"] == budget, (
                    f"{method} applied {manifest['n_edits_actual']} edits, "
                    f"expected {budget}"
                )

        # Test and validation splits are shared, so they cannot have been altered.
        test_before = (data_dir / "test.csv").read_bytes()
        valid_before = (data_dir / "valid.csv").read_bytes()
        print("  checks passed: matched budget honoured by all three arms\n")

        print("=" * 72)
        print("3. stand-in ranker + evaluate")
        print("=" * 72)
        results = tmp / "results.csv"
        for mode in ("popular", "random"):
            run_dir = tmp / "runs" / f"baseline_{mode}"
            run_dir.mkdir(parents=True, exist_ok=True)
            # reuse the baseline training file so only the ranker differs
            pd.read_csv(runs["baseline"] / "train_edited.csv", dtype=ID_DTYPE).to_csv(
                run_dir / "train_edited.csv", index=False
            )
            manifest = json.loads((runs["baseline"] / "manifest.json").read_text())
            manifest["run_name"] = f"baseline_{mode}"
            manifest["backbone"] = f"stand-in::{mode}"
            (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
            fake_ranker(data_dir, run_dir, mode=mode, k=50, seed=7)

        out = run(
            [
                sys.executable, str(SRC / "evaluate.py"),
                "--data", str(data_dir),
                "--run", str(tmp / "runs" / "baseline_popular"),
                str(tmp / "runs" / "baseline_random"),
                "--results", str(results),
                "--ks", "10", "20",
            ]
        )
        print(out)

        assert (data_dir / "test.csv").read_bytes() == test_before
        assert (data_dir / "valid.csv").read_bytes() == valid_before

        table = pd.read_csv(results).set_index("run_name")
        pop = table.loc["baseline_popular"]
        rnd = table.loc["baseline_random"]

        print("=" * 72)
        print("4. directional checks on the stand-in rankers")
        print("=" * 72)
        checks = [
            # A factor of three, not five: how far ARP separates depends on how
            # skewed the generated distribution is, and this file deliberately
            # uses a milder power law than real MovieLens.
            ("ARP is far higher for the popularity ranker", pop["arp@20"] > rnd["arp@20"] * 3),
            ("Gini is higher for the popularity ranker", pop["gini@20"] > rnd["gini@20"]),
            ("Coverage is lower for the popularity ranker", pop["coverage@20"] < rnd["coverage@20"]),
            ("APLT is lower for the popularity ranker", pop["aplt@20"] < rnd["aplt@20"]),
            ("Recall is higher for the popularity ranker", pop["recall@20"] > rnd["recall@20"]),
            ("every metric is finite", np.isfinite([pop["ndcg@20"], rnd["ndcg@20"]]).all()),
        ]
        for label, ok in checks:
            print(f"  [{'ok' if ok else 'FAIL'}] {label}")
        assert all(ok for _, ok in checks), "a directional check failed"

        print(
            f"\n  popular : arp={pop['arp@20']:.1f} gini={pop['gini@20']:.3f} "
            f"cov={pop['coverage@20']:.3f} aplt={pop['aplt@20']:.3f} "
            f"recall={pop['recall@20']:.4f}"
        )
        print(
            f"  random  : arp={rnd['arp@20']:.1f} gini={rnd['gini@20']:.3f} "
            f"cov={rnd['coverage@20']:.3f} aplt={rnd['aplt@20']:.3f} "
            f"recall={rnd['recall@20']:.4f}"
        )
        print(
            f"\n  tail recall support @20: popular="
            f"{int(pop['tail_recall_support@20'])} users, "
            f"random={int(rnd['tail_recall_support@20'])} users"
        )

        print("\nall stages passed")


if __name__ == "__main__":
    main()
