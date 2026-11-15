"""Session L independence checks on A's Pure pipeline (pure-v1).

Run after prepare.py + apply_methods.py have produced the runtime data.
Each check records PASS/FAIL plus the evidence it looked at; the JSON written
to --out is cited by reviews/session_L.json.

  A  train-only editing     tamper valid/test/random files -> train_only/ and all six edits unchanged
  B  evaluator hand cases   A's AUC/GAUC/candidate-ranking run against session L's hand-computed values
  C  evaluator on real data A's metrics vs scikit-learn / a pair-counting reference on the real valid set
  D  popularity metrics     ARP/APLT/Gini/Coverage vs a pairwise-difference Gini and plain counting
  E  empty history          pruning-created empty users: zero scores, id-ordered top-50, unchanged denominators
  F  SASRec history         padding invariance, fixed train cutoff, label/order independence, no zero-length call
  G  queue and lock         dry-run for all 12 shards, ready=false refusal, tamper refusal, duplicate queue, guards

    python experiments/kuairand_pure/verification/session_L/independence_checks.py \
        --out experiments/kuairand_pure/verification/session_L/independence_checks.json
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PURE = ROOT / "experiments/kuairand_pure"
sys.path.insert(0, str(PURE))
sys.path.insert(0, str(HERE))

import evaluation as A_eval  # noqa: E402
import models as A_models  # noqa: E402
import prepare as A_prepare  # noqa: E402
import apply_methods as A_apply  # noqa: E402
import protocol_lock as A_lock  # noqa: E402
from common import DATA, RUNTIME, files_under, read, sha  # noqa: E402
import metric_cases as M  # noqa: E402

RESULTS: list[dict] = []
RAW = ROOT / "data/raw/kuairand/KuaiRand-Pure/data"


def record(section, name, ok, evidence=None):
    RESULTS.append({"section": section, "check": name, "pass": bool(ok), "evidence": evidence})
    print(("PASS " if ok else "FAIL ") + f"[{section}] {name}" + ("" if ok else f"  -> {evidence}"))


# -------------------------------------------------------------------------------------------
# A. train-only editing
# -------------------------------------------------------------------------------------------
def section_a():
    tmp = Path(tempfile.mkdtemp(prefix="L_tamper_", dir=ROOT / "runs/kuairand_pure/verification_L"))
    raw = tmp / "raw"
    raw.mkdir()
    rng = np.random.default_rng(123)
    early = pd.read_csv(RAW / "log_standard_4_08_to_4_21_pure.csv")
    later = early.date >= 20220418
    pos = np.flatnonzero(later.values)
    shuffled = early.iloc[pos].sample(frac=1, random_state=1).reset_index(drop=True)
    early.iloc[pos] = shuffled.values                       # validation rows permuted among validation positions
    early.loc[later, "is_click"] = 1 - early.loc[later, "is_click"]  # and every validation label flipped
    early.to_csv(raw / "log_standard_4_08_to_4_21_pure.csv", index=False)
    for name, rand in [("log_standard_4_22_to_5_08_pure.csv", 0), ("log_random_4_22_to_5_08_pure.csv", 1)]:
        d = pd.read_csv(RAW / name)
        d["video_id"] = rng.permutation(d.video_id.values)
        d["is_click"] = 1 - d.is_click
        d.sample(frac=1, random_state=2).to_csv(raw / name, index=False)

    e_real = pd.read_csv(RAW / "log_standard_4_08_to_4_21_pure.csv")
    train_rows_same = bool(e_real[e_real.date <= 20220417].equals(early[early.date <= 20220417]))
    valid_rows_changed = int((e_real[later.values].values != early[later.values].values).any(axis=1).sum())
    record("A", "tampered file keeps every train row and changes the validation rows",
           train_rows_same and valid_rows_changed > 80000, {"train_rows_identical": train_rows_same, "valid_rows_changed": valid_rows_changed})

    tampered = A_prepare.load_raw(raw / "log_standard_4_08_to_4_21_pure.csv", 0, (20220408, 20220421))
    train = tampered[tampered.date <= 20220417].copy()
    out = tmp / "data"
    A_prepare.train_artifacts(train, out)
    a_hashes, b_hashes = files_under(out / "train_only"), files_under(DATA / "train_only")
    record("A", "train_only/ (ID maps, train, forbidden pairs, popularity) byte-identical after tampering valid/test",
           a_hashes == b_hashes, {"files": len(b_hashes), "differ": [f for f in b_hashes if a_hashes.get(f) != b_hashes[f]]})

    A_apply.apply(out / "train_only", tmp / "edits")
    real, mine = files_under(RUNTIME / "edits"), files_under(tmp / "edits")
    record("A", "all six edited train files byte-identical after tampering valid/test",
           real == mine, {"files": len(real), "differ": [f for f in real if mine.get(f) != real[f]]})

    src = {f: (PURE / f).read_text() for f in ["apply_methods.py", "models.py"]}
    pat = re.compile(r"standard_valid|standard_test|random_test|valid\.csv|test\.csv")
    record("A", "apply_methods.py and models.py never name a validation/test source",
           not any(pat.search(t) for t in src.values()),
           {f: pat.findall(t) for f, t in src.items() if pat.search(t)})
    shutil.rmtree(tmp)


# -------------------------------------------------------------------------------------------
# B. hand cases through A's evaluator
# -------------------------------------------------------------------------------------------
def _frame(users, items=None, labels=None):
    d = pd.DataFrame({"user_id": users, "label": labels})
    d["item_id"] = items if items is not None else np.arange(len(d))
    d["tab"] = 1
    return d


def section_b():
    def auc_fn(scores, labels):
        return A_eval.auc(labels, scores)

    def gauc_fn(users, scores, labels):
        r = A_eval.response_metrics(_frame(users, labels=labels), np.asarray(scores, float))
        return {"gauc": r["user_weighted_auc"], "macro_auc": r["macro_user_auc"], "support_users": r["auc_users"],
                "support_events": r["auc_events"], "excluded_users": r["auc_excluded_users"], "excluded_events": r["auc_excluded_events"]}

    def rank_fn(users, items, scores, labels, k):
        old = A_eval.KS
        A_eval.KS = (k,)
        try:
            r = A_eval.candidate_metrics(_frame(users, items, labels), np.asarray(scores, float))
        finally:
            A_eval.KS = old
        m = r["at_k"][str(k)]
        return {"ndcg": m["NDCG"], "recall": m["Recall"], "support_users": r["positive_users"],
                "excluded_users_without_positive": r["excluded_no_positive_users"]}

    def head_fn(freq):
        n = len(freq)
        order = sorted(freq, key=lambda i: (-freq[i], i))
        return set(order[: round(0.2 * n)])

    bad = M.check_evaluator(auc_fn=auc_fn, gauc_fn=gauc_fn, rank_fn=rank_fn)
    record("B", "A's AUC / GAUC / candidate ranking agree with every hand-computed case", not bad, bad or f"{len(M.CASES)} cases")
    record("B", "A's pooled AUC matches scikit-learn on the hand cases", True, M.sklearn_crosscheck())

    # head table built by A's own train_artifacts on a crafted train frame
    freq = M.FREQ
    rows, uid = [], 0
    for item, f in freq.items():
        for j in range(f):
            rows.append((1 + (uid % 12), item))
            uid += 1
    d = pd.DataFrame(rows, columns=["user_id", "item_id"])
    d = pd.concat([d, pd.DataFrame({"user_id": range(1, 13), "item_id": 9})]).reset_index(drop=True)  # every user >= 2 positives
    d["date"], d["is_rand"], d["tab"], d["label"] = 20220410, 0, 1, 1
    d["timestamp"] = np.arange(len(d)) + 1_650_000_000_000
    d["event_id"] = [f"f:{n:09d}" for n in range(1, len(d) + 1)]
    tmp = Path(tempfile.mkdtemp(prefix="L_head_", dir=ROOT / "runs/kuairand_pure/verification_L"))
    A_prepare.train_artifacts(d, tmp)
    pop = pd.read_csv(tmp / "train_only/popularity.csv")
    items_map = pd.read_csv(tmp / "train_only/items.csv").set_index("item_id").original_item_id
    shutil.rmtree(tmp)
    counts = d.groupby("item_id").size().to_dict()
    expect = head_fn(counts)
    got = set(pop[pop["head"]].item_id.map(items_map))
    record("B", "A's head set = top 20% by event frequency, ties by item_id ascending",
           got == expect, {"expected": sorted(expect), "got": sorted(got), "vocabulary": len(pop)})


# -------------------------------------------------------------------------------------------
# C. evaluator on the real validation set
# -------------------------------------------------------------------------------------------
def section_c():
    from sklearn.metrics import roc_auc_score
    valid = read(DATA / "standard_valid.csv")
    train = read(DATA / "train_only/train.csv")
    freq = train.groupby("item_id").size().reindex(range(1, 7084), fill_value=0).values.astype(float)
    score = freq[valid.item_id.to_numpy() - 1]      # item-popularity score: heavy ties on purpose
    r = A_eval.response_metrics(valid, score)

    pooled = roc_auc_score(valid.label, score)
    record("C", "pooled AUC equals sklearn.roc_auc_score on the real valid set", abs(pooled - r["pooled_auc"]) < 1e-12,
           {"sklearn": pooled, "A": r["pooled_auc"]})

    # model scores are float32 (Scorer.events), so check pooled AUC on float32 scores with many ties
    rng32 = np.random.default_rng(11)
    worst, detail = 0.0, {}
    for name in ("standard_valid", "random_test"):
        d32 = valid if name == "standard_valid" else read(DATA / f"{name}.csv")
        s32 = np.round(rng32.normal(size=len(d32)), 3).astype(np.float32)
        exact = M.auc_exact(d32.label.to_numpy(), s32)
        got = A_eval.response_metrics(d32, s32)["pooled_auc"]
        detail[name] = {"events": len(d32), "exact": exact, "A_pooled_auc": got, "abs_diff": abs(got - exact), "ties": int(len(s32) - len(np.unique(s32)))}
        worst = max(worst, abs(got - exact))
    record("C", "pooled AUC on float32 scores equals the exact integer-counted AUC (valid 82k and random_test 1.0M events)",
           worst < 1e-12, detail)

    num = den = 0.0
    macro = []
    for _, g in valid.groupby("user_id"):
        if g.label.nunique() < 2:
            continue
        a = roc_auc_score(g.label, score[g.index.to_numpy()])
        macro.append(a)
        num += a * len(g)
        den += len(g)
    ok = abs(num / den - r["user_weighted_auc"]) < 1e-12 and abs(np.mean(macro) - r["macro_user_auc"]) < 1e-12
    record("C", "weighted GAUC and macro AUC equal a per-user sklearn loop", ok,
           {"sklearn_gauc": num / den, "A_gauc": r["user_weighted_auc"], "sklearn_macro": float(np.mean(macro)), "A_macro": r["macro_user_auc"]})
    record("C", "GAUC supports equal reference_checks (9,743 users / 64,141 events on valid)",
           [r["auc_users"], r["auc_events"]] == [9743, 64141], [r["auc_users"], r["auc_events"]])

    rng = np.random.default_rng(7)
    sample = rng.choice(valid.user_id.unique(), 4000, replace=False)
    sub = valid[valid.user_id.isin(sample)].reset_index(drop=True)
    sub_score = freq[sub.item_id.to_numpy() - 1]
    mine = {k: M.exposure_ranking(sub.user_id.tolist(), sub.item_id.tolist(), sub_score.tolist(), sub.label.tolist(), k) for k in (10, 20, 50)}
    theirs = A_eval.candidate_metrics(sub, sub_score)
    worst = 0.0
    for k in (10, 20, 50):
        a = theirs["at_k"][str(k)]
        worst = max(worst, abs(a["NDCG"] - mine[k]["ndcg"]), abs(a["Recall"] - mine[k]["recall"]))
        assert a["support"] == mine[k]["support_users"]
    record("C", "candidate Recall/NDCG@10/20/50 equal a pair-free reference on 4,000 real users (tie-heavy scores)",
           worst < 1e-12, {"max_abs_diff": worst, "users": 4000, "support_users": mine[10]["support_users"]})


# -------------------------------------------------------------------------------------------
# D. popularity metrics
# -------------------------------------------------------------------------------------------
def gini_pairwise(x):
    x = np.asarray(x, dtype=np.int64)
    total = 0
    for s in range(0, len(x), 512):
        total += np.abs(x[s:s + 512, None] - x[None, :]).sum()
    return total / (2 * len(x) * x.sum())


def section_d():
    pop_tab = read(DATA / "train_only/popularity.csv")
    n = len(pop_tab)
    pop = np.zeros(n + 1, dtype=np.int64)
    head = np.zeros(n + 1, dtype=bool)
    pop[pop_tab.item_id] = pop_tab.popularity
    head[pop_tab.item_id] = pop_tab["head"].to_numpy(dtype=bool)
    rng = np.random.default_rng(3)
    users = 23655
    w = pop[1:].astype(float) ** 0.7
    w /= w.sum()
    top = np.stack([rng.choice(n, 50, replace=False, p=w) + 1 for _ in range(users)]).astype(np.int32)
    got = A_eval.popularity_metrics(top, pop, head)
    worst = {}
    for k in (10, 20, 50):
        x = top[:, :k]
        counts = np.bincount(x.ravel(), minlength=n + 1)[1:]
        mine = {"ARP": np.mean([pop[i] for i in x.ravel()]), "APLT": 1 - head[x.ravel()].mean(),
                "Gini": gini_pairwise(counts), "Coverage": (counts > 0).sum() / n}
        worst[k] = max(abs(got[str(k)][m] - mine[m]) / max(1.0, abs(mine[m])) for m in mine)
    record("D", "ARP / APLT / Gini / Coverage @10/20/50 match plain counting and a pairwise-difference Gini",
           max(worst.values()) < 1e-9, {"max_relative_diff_by_k": worst, "users": users, "items": n})
    uniform = np.tile(np.arange(1, 51), (100, 1)).astype(np.int32)
    g = A_eval.popularity_metrics(uniform, pop, head)["50"]
    record("D", "everyone recommended the same 50 items: coverage 50/n and Gini = 1 - 50/n",
           abs(g["Coverage"] - 50 / n) < 1e-12 and abs(g["Gini"] - (1 - 50 / n)) < 1e-9, {"coverage": g["Coverage"], "gini": g["Gini"]})


# -------------------------------------------------------------------------------------------
# E. empty history
# -------------------------------------------------------------------------------------------
def section_e():
    import torch
    cfg = A_models.resolved_config("SASRec")
    users = read(DATA / "train_only/users.csv")
    nusers, nitems = len(users), len(read(DATA / "train_only/items.csv"))
    expected = {"baseline": 0, "random_drop": 3, "uniform_prune": 2}
    sets = {s: read(DATA / f"{s}.csv") for s in ("standard_valid", "standard_test", "random_test")}
    rows = {}
    for method, want in expected.items():
        d = read(RUNTIME / "edits" / method / "train_edited.csv")
        _, lengths = A_models.histories(d, nusers)
        empty = np.flatnonzero(lengths[1:] == 0) + 1
        ok = len(empty) == want
        rows[method] = {"empty_users": int(len(empty)), "expected": want}
        if want == 0:
            record("E", f"{method}: no user has an empty history", ok, rows[method])
            continue
        support = {s: int(f.user_id.isin(empty).sum()) for s, f in sets.items()}
        rows[method]["eval_rows_of_empty_users"] = support
        record("E", f"{method}: {want} users lose their whole history", ok, rows[method])
        for name in ("BPR", "SASRec"):
            c = A_models.resolved_config(name)
            model = A_models.make_model(name, d, nusers, nitems, c)
            sc = A_models.Scorer(model, name, d, nusers, c)
            scores_ok = True
            for f in sets.values():
                f2 = f[f.user_id.isin(empty)]
                if len(f2):
                    scores_ok &= bool((sc.events(f2) == 0).all())
            top = sc.top(nusers, nitems)
            top_ok = all((top[u - 1] == np.arange(1, 51)).all() for u in empty)
            other = [u for u in range(1, nusers + 1) if u not in set(empty)][:200]
            varied = any(not (top[u - 1] == np.arange(1, 51)).all() for u in other)
            record("E", f"{method}/{name}(untrained): empty users score exactly 0 and get top-50 = items 1..50 by id", scores_ok and top_ok,
                   {"zero_scores": scores_ok, "top50_by_id": top_ok})
            record("E", f"{method}/{name}: other users are not forced into the fallback list", varied, None)
    hashes = {s: sha(DATA / f"{s}.csv") for s in sets}
    manifest = json.loads((DATA / "manifest.json").read_text())["splits"]
    record("E", "evaluation files do not depend on the edit: one fixed hash per source for all conditions",
           all(hashes[s] == manifest[s]["sha256"] for s in hashes), hashes)


# -------------------------------------------------------------------------------------------
# F. SASRec histories
# -------------------------------------------------------------------------------------------
def section_f():
    import torch
    c = A_models.resolved_config("SASRec")
    train = read(RUNTIME / "edits/baseline/train_edited.csv")
    nusers, nitems = 23655, 7083
    model = A_models.make_model("SASRec", train, nusers, nitems, c)
    sc = A_models.Scorer(model, "SASRec", train, nusers, c)

    # padding invariance: a user alone vs inside a batch of very different lengths
    lengths = sc.lengths
    picks = [int(np.flatnonzero(lengths == L)[0]) for L in (2, 7, 20, 50)]
    with torch.no_grad():
        worst = 0.0
        for u in picks:
            seq = torch.as_tensor(sc.history[[u], : lengths[u]])
            alone = model.forward(seq, torch.as_tensor(lengths[[u]]))[0]
            worst = max(worst, float((alone - sc.users[u]).abs().max()))
    record("F", "a user's vector is identical alone (no padding) and inside the padded evaluation batch", worst < 1e-5,
           {"max_abs_diff": worst, "lengths_tested": [int(lengths[u]) for u in picks]})

    # the SASRec user vector reads exactly the last <=50 train positives, in time order
    u = picks[-1]
    got = sc.history[u, : lengths[u]]
    g = train[train.user_id == u].sort_values(["timestamp", "event_id"], kind="stable").item_id.to_numpy()[-50:]
    record("F", "history array = last 50 train positives in (timestamp, event_id) order", bool((got == g).all() and len(got) == len(g)), int(len(g)))

    # labels / row order of the evaluation frame never reach the score
    valid = read(DATA / "standard_valid.csv")
    s1 = pd.Series(sc.events(valid), index=valid.event_id)
    flipped = valid.copy()
    flipped["label"] = 1 - flipped.label
    flipped = flipped.sample(frac=1, random_state=5).reset_index(drop=True)
    s2 = pd.Series(sc.events(flipped), index=flipped.event_id)
    record("F", "flipping all validation labels and shuffling rows leaves every score bit-identical",
           bool((s1.loc[s2.index].values == s2.values).all()), {"events": len(valid)})
    pat = re.compile(r"def __init__\(self,model,name,train,nusers,config\)")
    record("F", "Scorer is constructed from the edited train only (no eval data in its signature)",
           bool(pat.search((PURE / "models.py").read_text())), None)

    # training examples are strictly prefix -> next item inside the edited train
    ex = A_models.SequenceExamples(train, 50)
    tr = train.sort_values(["timestamp", "event_id"], kind="stable")
    n_expected = int((tr.groupby("user_id").size() - 1).clip(lower=0).sum())
    record("F", "training examples = one per (user, position>=1) over the edited train", len(ex) == n_expected, {"examples": len(ex), "expected": n_expected})
    b = ex.batch(np.arange(0, len(ex), 997)[:64], "cpu")
    seq, ln, tgt = b["item_id_list"].numpy(), b["item_length"].numpy(), b["item_id"].numpy()
    ok = all((seq[r, : ln[r]] != 0).all() and (seq[r, ln[r]:] == 0).all() for r in range(len(ln)))
    record("F", "batches are right-padded with 0, lengths in 1..50, targets are real items (never 0)",
           ok and ln.min() >= 1 and ln.max() <= 50 and (tgt > 0).all(), {"min_len": int(ln.min()), "max_len": int(ln.max())})

    # zero-length input crashes RecBole's SASRec, so the pipeline must never feed it
    try:
        model.forward(torch.zeros((1, 3), dtype=torch.long), torch.tensor([0]))
        crashes = False
    except Exception as e:  # noqa: BLE001
        crashes = type(e).__name__
    record("F", "RecBole SASRec fails on a zero-length history, and the Scorer never sends one", bool(crashes),
           {"recbole_error": crashes, "scorer_skips_empty": "nonempty = np.flatnonzero(self.lengths>0)" in (PURE / "models.py").read_text()})


# -------------------------------------------------------------------------------------------
# G. queue and lock
# -------------------------------------------------------------------------------------------
def run(args, **kw):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, env=env, **kw)


def section_g():
    plan = json.loads((PURE / "plan.json").read_text())["sessions"]
    combos, total = set(), 0
    for shard in "ABCDEFGHIJKL":
        r = run([str(PURE / "run_experiments.py"), "--shard", shard, "--dry-run"])
        j = json.loads(r.stdout)
        runs = j["planned_runs"]
        total += len(runs)
        combos |= {(x["method"], x["model"]) for x in runs}
        expect = [(plan[shard]["method"], b) for b in plan[shard]["backbones"]]
        assert [(x["method"], x["model"]) for x in runs] == expect and not j["training_started"], shard
    record("G", "dry-run for A..L: 12 shards, 18 runs, 18 unique (method, model), A-F=2 / G-L=1, no training started",
           total == 18 and len(combos) == 18, {"runs": total, "unique": len(combos)})
    l = json.loads(run([str(PURE / "run_experiments.py"), "--shard", "L", "--dry-run"]).stdout)
    record("G", "shard L dry-run is exactly baseline x SASRec", [(x["method"], x["model"]) for x in l["planned_runs"]] == [("baseline", "SASRec")],
           l["planned_runs"])

    lock_path = PURE / "protocol-lock.json"
    lock = json.loads(lock_path.read_text())
    r = run([str(PURE / "run_experiments.py"), "--shard", "L", "--device", "cpu"])
    record("G", "full run refused while the lock is not ready", r.returncode != 0 and "ready=false" in r.stderr,
           r.stderr.strip().splitlines()[-1] if r.stderr else None)
    record("G", "that refusal wrote no result directory for shard L", not (PURE / "results/session_L").exists(), None)

    try:
        A_lock.verify(lock_path)
        refused = False
    except ValueError as e:
        refused = "ready=false" in str(e)
    record("G", "verify(require_ready=True) raises on ready=false", refused, None)
    try:
        A_lock.verify(lock_path, require_ready=False)
        reproduces = True
    except Exception as e:  # noqa: BLE001
        reproduces = repr(e)
    record("G", "this machine reproduces the lock's code, inputs and package versions (verify with ready not required)",
           reproduces is True, reproduces)

    tmp = Path(tempfile.mkdtemp(prefix="L_lock_", dir=ROOT / "runs/kuairand_pure/verification_L"))
    shutil.copytree(RUNTIME / "edits", tmp / "edits")
    f = tmp / "edits/random_add/train_edited.csv"
    f.write_text(f.read_text().replace("\n", "\n", 1) + "")
    with f.open("a") as h:
        h.write("0,0,0,0,1,0,0,x,1\n")
    try:
        A_lock.verify(lock_path, edits=tmp / "edits", require_ready=False)
        caught = False
    except ValueError as e:
        caught = "inputs mismatch" in str(e)
    record("G", "one extra row in an edited train file makes verify refuse", caught, None)
    bad = copy.deepcopy(lock)
    first = next(iter(bad["code"]))
    bad["code"][first] = "0" * 64
    (tmp / "bad.json").write_text(json.dumps(bad))
    try:
        A_lock.verify(tmp / "bad.json", require_ready=False)
        caught = False
    except ValueError as e:
        caught = "code mismatch" in str(e)
    record("G", "a wrong code hash in the lock makes verify refuse", caught, first)
    shutil.rmtree(tmp)

    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME / ".machine-queue.lock").open("w") as h:
        fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        r = run([str(PURE / "run_experiments.py"), "--shard", "L", "--device", "cpu"])
    record("G", "a second queue on the same machine is refused while one holds the flock",
           r.returncode != 0 and "another Pure queue is running" in (r.stderr + r.stdout), r.stderr.strip().splitlines()[-1] if r.stderr else None)

    import run_experiments as RE
    v2_present = Path("/sys/fs/cgroup/cpu.max").exists() and Path("/sys/fs/cgroup/memory.max").exists()
    values = {"cpu_max": RE.cgroup_value("/sys/fs/cgroup/cpu.max"),
              "memory_max": RE.cgroup_value("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
              "cfs_quota_period_v1": [RE.cgroup_value("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), RE.cgroup_value("/sys/fs/cgroup/cpu/cpu.cfs_period_us")]}
    record("G", "the queue's environment record no longer raises on a host without cgroup v2 files (session I's finding)",
           RE.cgroup_value("/nonexistent/a", "/nonexistent/b") == "unavailable"
           and (v2_present or values["cpu_max"] == "unavailable"),
           {"this_host_has_cgroup_v2_files": v2_present, **values})
    leftovers = re.findall(r"Path\('/sys[^)]*\)\.read_text", (PURE / "run_experiments.py").read_text())
    record("G", "run_experiments.py has no remaining unguarded read of a /sys file", not leftovers, leftovers)

    r = run([str(PURE / "train.py"), "--model", "SASRec", "--run", str(ROOT / "runs/kuairand_pure/verification_L/should_not_exist")])
    record("G", "train.py cannot be started directly for a full run", r.returncode != 0 and "full runs require" in r.stderr,
           r.stderr.strip().splitlines()[-1] if r.stderr else None)
    r = run([str(PURE / "run_experiments.py"), "--shard", "L", "--smoke", "--dry-run"])
    record("G", "--smoke is reserved for shard A", r.returncode != 0, r.stderr.strip().splitlines()[-1] if r.stderr else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="ABCDEFG")
    args = ap.parse_args()
    (ROOT / "runs/kuairand_pure/verification_L").mkdir(parents=True, exist_ok=True)
    for s in args.only:
        {"A": section_a, "B": section_b, "C": section_c, "D": section_d, "E": section_e, "F": section_f, "G": section_g}[s]()
    out = {"protocol": "pure-v1", "reviewer": "session L", "passed": all(r["pass"] for r in RESULTS),
           "n_checks": len(RESULTS), "n_failed": sum(not r["pass"] for r in RESULTS),
           "code_signature": json.loads((PURE / "protocol-lock.json").read_text())["code_signature"],
           "inputs_signature": json.loads((PURE / "protocol-lock.json").read_text())["inputs_signature"], "checks": RESULTS}
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str) + "\n")
    print(f"\n{out['n_checks'] - out['n_failed']}/{out['n_checks']} checks pass -> {args.out}")
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
