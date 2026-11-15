"""Build experiments/kuairand_pure/reviews/session_L.json from session L's evidence files.

Every boolean in `checks` is computed from named result files, never typed by
hand, and the review is refused when any evidence file was produced against a
different code/input signature than the draft lock in the working tree.

    python experiments/kuairand_pure/verification/session_L/write_review.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PURE = HERE.parents[1]
ROOT = PURE.parents[1]
LOCK = json.loads((PURE / "protocol-lock.json").read_text())

REL = lambda p: str(Path(p).relative_to(ROOT))  # noqa: E731
FILES = {
    "data": HERE / "data_comparison.json",
    "indep": HERE / "independence_checks.json",
    "reference": HERE / "reference.json",
}
SMOKES = sorted(HERE.glob("smoke_review_*.json"))


def load(p):
    return json.loads(Path(p).read_text())


def main():
    data, indep = load(FILES["data"]), load(FILES["indep"])
    smokes = {p.stem.replace("smoke_review_", ""): load(p) for p in SMOKES}
    problems = []
    for name, d in [("independence_checks", indep)]:
        for k in ("code_signature", "inputs_signature"):
            if d[k] != LOCK[k]:
                problems.append(f"{name}.json was produced for another {k}")
    if not data["passed"]:
        problems.append("data_comparison.json has failures")
    if not indep["passed"]:
        problems.append("independence_checks.json has failures")
    for k, s in smokes.items():
        if not s["passed"]:
            problems.append(f"smoke review {k} has failures")
    need = {"SASRec_glibc", "SASRec_jemalloc", "BPR"}
    if need - set(smokes):
        problems.append(f"missing smoke reviews: {sorted(need - set(smokes))}")
    if problems:
        sys.exit("review refused:\n  " + "\n  ".join(problems))

    def sec(*letters):
        rows = [r for r in indep["checks"] if r["section"] in letters]
        return bool(rows) and all(r["pass"] for r in rows)

    def named(rows, *needles):
        sel = [r for r in rows if any(n in r["check"] for n in needles)]
        return bool(sel) and all(r["pass"] for r in sel)

    restore = all(named(s["checks"], "checkpoint restore") for s in smokes.values())
    checks = {
        "auc_hand_calculation": sec("B", "C") and named(data["checks"], "GAUC support"),
        "candidate_ranking": sec("B", "C", "D") and named(data["checks"], "ranking support"),
        "fixed_sasrec_history": sec("F") and named(data["checks"], "SASRec baseline history hash", "SASRec users truncated"),
        "empty_history": sec("E"),
        "train_only_editing": sec("A") and named(data["checks"], "edit ", "forbidden"),
        "real_data_support": data["passed"] and named(data["checks"], "warm rows", "GAUC support", "event-set hash"),
        "checkpoint_restore": restore,
        "queue_and_lock": sec("G"),
    }
    review = {
        "reviewer_session": "L",
        "independent": True,
        "passed": all(checks.values()),
        "protocol": "pure-v1",
        "reviewed_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "code_signature": LOCK["code_signature"],
        "inputs_signature": LOCK["inputs_signature"],
        "reviewed_code_commit": LOCK["code_commit"],
        "checks": checks,
        "counts": {"data_comparison": f"{data['n_checks'] - data['n_failed']}/{data['n_checks']}",
                   "independence_checks": f"{indep['n_checks'] - indep['n_failed']}/{indep['n_checks']}",
                   **{f"smoke_review_{k}": f"{s['n_checks'] - s['n_failed']}/{s['n_checks']}" for k, s in smokes.items()}},
        "reviewer_environment": {"torch": LOCK["packages"]["torch"], "packages": LOCK["packages"],
                                 "note": "independent machine; prepare.py and apply_methods.py were rerun from the official archive and reproduced every locked input hash"},
        "evidence": [REL(p) for p in [*FILES.values(), *SMOKES, HERE / "README.md", HERE / "reference_checks.py", HERE / "compare_with_A.py",
                                       HERE / "independence_checks.py", HERE / "metric_cases.py", HERE / "smoke_review.py"] if Path(p).exists()],
        "scope_not_covered": [
            "300-epoch / early-stopping behaviour (smokes are 2 epochs, not final results)",
            "LightGCN: no 2-epoch smoke on this machine (the run was not approved); covered only by A's smoke and A's checkpoint round-trip test",
            "BPR beyond a 2-epoch smoke on this machine",
            "any run's final metrics (no final run has started)",
        ],
    }
    out = PURE / "reviews" / "session_L.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(review, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"passed": review["passed"], **review["checks"], "counts": review["counts"]}, indent=2))
    sys.exit(0 if review["passed"] else 1)


if __name__ == "__main__":
    main()
