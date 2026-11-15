"""Session L re-check of one finished Pure smoke (or final) run directory.

Takes the files a run wrote - manifest, epochs.csv, exported exposure scores,
top50.csv.gz, best.pth - and recomputes what can be recomputed without A's
evaluation code: pooled AUC and GAUC with scikit-learn from the score export,
the popularity metrics from top50 by plain counting, and the checkpoint
restore by loading best.pth into a fresh model in a new process and comparing
every exported validation score bit for bit.

    python experiments/kuairand_pure/verification/session_L/smoke_review.py \
        --run runs/kuairand_pure/verification_L/smoke_SASRec_baseline --model SASRec \
        --out experiments/kuairand_pure/verification/session_L/smoke_review_SASRec_glibc.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "experiments/kuairand_pure"))
sys.path.insert(0, str(HERE))
from common import DATA, RUNTIME, read  # noqa: E402
import evaluation as A_eval  # noqa: E402
import models as A_models  # noqa: E402
import metric_cases as M  # noqa: E402
from independence_checks import gini_pairwise  # noqa: E402

out: list[dict] = []


def rec(name, ok, evidence=None):
    out.append({"check": name, "pass": bool(ok), "evidence": evidence})
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -> {evidence}"))


def gauc_sklearn(d, s):
    num = den = 0.0
    for _, g in d.groupby("user_id"):
        if g.label.nunique() < 2:
            continue
        num += roc_auc_score(g.label, s[g.index.to_numpy()]) * len(g)
        den += len(g)
    return num / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", default="baseline")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pre-fix", action="store_true",
                    help="run was produced before evaluation.auc cast scores to float64; allow 1e-7 on pooled AUC only")
    a = ap.parse_args()
    run = a.run
    m = json.loads((run / "manifest.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    ep = pd.read_csv(run / "epochs.csv")

    rec("manifest: completed, exit 0, training and evaluation done",
        m["state"] == "completed" and m["exit_code"] == 0 and m["training_completed"] and m["evaluation_completed"],
        {k: m.get(k) for k in ("state", "exit_code", "smoke", "epochs_trained", "best_epoch")})
    scored = ep.dropna(subset=["valid_gauc"])
    first_best = int(scored.valid_gauc.idxmax())
    rec("best_epoch is the first epoch with the highest validation GAUC (strict improvement)",
        int(scored.loc[first_best, "epoch"]) == m["best_epoch"] and abs(scored.valid_gauc.max() - m["best_valid_gauc"]) < 1e-15,
        {"best_epoch": m["best_epoch"], "best_valid_gauc": m["best_valid_gauc"]})

    sets = {s: read(DATA / f"{s}.csv") for s in ("standard_valid", "standard_test", "random_test")}
    scores = {}
    for s, d in sets.items():
        e = pd.read_csv(run / f"{s}-scores.csv.gz", dtype={"event_id": str})
        same_events = e.event_id.tolist() == d.event_id.tolist()
        same_labels = (e.label.values == d.label.values).all() and (e.user_id.values == d.user_id.values).all() and (e.item_id.values == d.item_id.values).all()
        rec(f"{s}: score export has exactly the evaluation events, in order, with the original labels, finite scores",
            same_events and bool(same_labels) and bool(np.isfinite(e.score.values).all()),
            {"rows": len(e), "expected": len(d)})
        scores[s] = e.score.to_numpy()
        pooled = roc_auc_score(d.label, scores[s])
        gauc = gauc_sklearn(d, scores[s])
        mm = metrics[s]
        tol = 1e-7 if a.pre_fix else 1e-9
        rec(f"{s}: GAUC recomputed with scikit-learn from the export matches the run's metric (1e-9)",
            abs(gauc - mm["user_weighted_auc"]) < 1e-9, {"sklearn_gauc": gauc, "run_gauc": mm["user_weighted_auc"]})
        rec(f"{s}: pooled AUC recomputed with scikit-learn from the export matches the run's metric ({tol:g}" + (", run predates the float64 fix" if a.pre_fix else "") + ")",
            abs(pooled - mm["pooled_auc"]) < tol,
            {"sklearn_pooled": pooled, "run_pooled": mm["pooled_auc"], "abs_diff": abs(pooled - mm["pooled_auc"])})
        s32 = scores[s].astype(np.float32)
        exact = M.auc_exact(d.label.to_numpy(), s32)
        fixed = A_eval.response_metrics(d, s32)
        rec(f"{s}: A's current evaluation code on the exported float32 scores gives the exact pooled AUC and the same GAUC",
            abs(fixed["pooled_auc"] - exact) < 1e-12 and abs(fixed["user_weighted_auc"] - gauc) < 1e-12 and abs(exact - pooled) < 1e-12,
            {"exact_integer_count": exact, "current_code": fixed["pooled_auc"], "sklearn": pooled})
    rec("standard_valid GAUC in the export equals the best validation score recorded during training",
        abs(gauc_sklearn(sets["standard_valid"], scores["standard_valid"]) - m["best_valid_gauc"]) < 1e-9, m["best_valid_gauc"])

    # ---- checkpoint restore in a fresh process ----------------------------------------------
    train = read(RUNTIME / "edits" / a.method / "train_edited.csv")
    nusers, nitems = len(read(DATA / "train_only/users.csv")), len(read(DATA / "train_only/items.csv"))
    c = A_models.resolved_config(a.model)
    model = A_models.make_model(a.model, train, nusers, nitems, c)
    ck = torch.load(run / "best.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(ck["state_dict"])
    sc = A_models.Scorer(model, a.model, train, nusers, c)
    again = sc.events(sets["standard_valid"])
    rec("checkpoint restore: a fresh model loaded from best.pth reproduces every exported validation score bit for bit",
        bool(np.array_equal(again, scores["standard_valid"].astype(np.float32))),
        {"epoch_in_checkpoint": int(ck["epoch"]), "max_abs_diff": float(np.abs(again - scores["standard_valid"]).max())})
    rec("checkpoint epoch and score match the manifest", int(ck["epoch"]) == m["best_epoch"] and abs(ck["valid_gauc"] - m["best_valid_gauc"]) < 1e-15, None)

    # ---- top-50 and popularity metrics from the file ----------------------------------------
    t = pd.read_csv(run / "top50.csv.gz")
    top = t.sort_values(["user_id", "rank"]).item_id.to_numpy().reshape(nusers, 50)
    rec("top50: one row of 50 distinct vocabulary items for each of the 23,655 users",
        len(t) == nusers * 50 and top.min() >= 1 and top.max() <= nitems and all(len(set(r)) == 50 for r in top),
        {"rows": len(t)})
    pop_tab = read(DATA / "train_only/popularity.csv")
    pop = np.zeros(nitems + 1, dtype=np.int64)
    head = np.zeros(nitems + 1, dtype=bool)
    pop[pop_tab.item_id] = pop_tab.popularity
    head[pop_tab.item_id] = pop_tab["head"].to_numpy(dtype=bool)
    worst = 0.0
    for k in (10, 20, 50):
        x = top[:, :k].ravel()
        counts = np.bincount(x, minlength=nitems + 1)[1:]
        mine = {"ARP": pop[x].mean(), "APLT": 1 - head[x].mean(), "Gini": gini_pairwise(counts), "Coverage": (counts > 0).sum() / nitems}
        for key, v in mine.items():
            worst = max(worst, abs(v - metrics["full_vocabulary"][str(k)][key]) / max(1.0, abs(v)))
    rec("popularity metrics recomputed from top50.csv.gz match the run's full_vocabulary metrics", worst < 1e-9, {"max_relative_diff": worst})

    res = {"run": str(a.run.resolve().relative_to(ROOT)), "model": a.model, "method": a.method, "passed": all(r["pass"] for r in out),
           "n_checks": len(out), "n_failed": sum(not r["pass"] for r in out), "checks": out,
           "epochs": ep.to_dict(orient="records"),
           "summary": {"peak_rss_kib": m.get("peak_rss_kib"), "elapsed_seconds": m.get("elapsed_seconds"), "timings": m.get("timings")}}
    a.out.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str) + "\n")
    print(f"\n{res['n_checks'] - res['n_failed']}/{res['n_checks']} checks pass -> {a.out}")
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
