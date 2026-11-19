"""Is L's resumable SASRec training bit-identical to A's fit, and is resuming bit-identical to not stopping?

Four training runs of the real SASRec on a real-data subset (users 1..4000 of
the fixed mapping, same edited baseline train, same standard_valid rows of
those users, 4 epochs, validation every epoch), each phase in its own Python
process so a resume really starts from a cold interpreter:

  orig       A's original train.fit
  resumable  extension_L/resume_fit.fit_resumable, uninterrupted
  part1      fit_resumable stopped right after epoch 2 (state saved)
  resume     fit_resumable started again in the same directory, continues at epoch 3
  again      started once more after completion: must return at once without training

Pass criteria: orig == resumable == (part1 + resume) on every epoch's loss and
validation GAUC (exact floats), best epoch, best score, the best.pth bytes and
the SHA-256 of the final model weights; `again` adds no epoch.

    python experiments/kuairand_pure/verification/session_L/resume_equivalence.py \
        --out experiments/kuairand_pure/verification/session_L/resume_equivalence.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PURE = ROOT / "experiments/kuairand_pure"
sys.path.insert(0, str(PURE))
sys.path.insert(0, str(PURE / "extension_L"))
WORK = ROOT / "runs/kuairand_pure/verification_L/resume_test"
USERS = 4000
EPOCHS = 4


def phase(mode: str, d: Path) -> None:
    import numpy as np
    import torch
    import train as A_train
    from common import DATA, RUNTIME, read
    from models import make_model, resolved_config
    import resume_fit

    torch.set_num_threads(4)
    c = resolved_config("SASRec")
    c.update(epochs=EPOCHS, eval_step=1)
    nusers = len(read(DATA / "train_only/users.csv"))
    nitems = len(read(DATA / "train_only/items.csv"))
    train = read(RUNTIME / "edits/baseline/train_edited.csv")
    train = train[train.user_id <= USERS].reset_index(drop=True)
    valid = read(DATA / "standard_valid.csv")
    valid = valid[valid.user_id <= USERS].reset_index(drop=True)
    d.mkdir(parents=True, exist_ok=True)
    model = make_model("SASRec", train, nusers, nitems, c)
    stopped = False
    if mode == "orig":
        best_epoch, best, history = A_train.fit(model, "SASRec", train, valid, nusers, nitems, c, d)
    else:
        try:
            best_epoch, best, history = resume_fit.fit_resumable(
                model, "SASRec", train, valid, nusers, nitems, c, d, _stop_after=2 if mode == "part1" else None)
        except resume_fit.StopForTest:
            stopped = True
            best_epoch, best, history = None, None, None
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    out = {"mode": mode, "stopped_after_epoch_2": stopped, "best_epoch": best_epoch, "best": best,
           "final_weights_sha256": h.hexdigest(), "train_users": USERS, "train_events": len(train), "valid_events": len(valid),
           "history": None if history is None else [
               {k: row[k] for k in ("epoch", "loss", "valid_gauc", "consecutive_nonimprovements") if k in row} for row in history]}
    (d / f"result_{mode}.json").write_text(json.dumps(out, indent=2) + "\n")


def run_phase(mode: str, d: Path) -> dict:
    r = subprocess.run([sys.executable, __file__, "--phase", mode, "--dir", str(d)], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"phase {mode} failed:\n{r.stderr[-2000:]}")
    return json.loads((d / f"result_{mode}.json").read_text())


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--phase")
    ap.add_argument("--dir", type=Path)
    a = ap.parse_args()
    if a.phase:
        phase(a.phase, a.dir)
        return
    import shutil
    if WORK.exists():
        shutil.rmtree(WORK)
    orig = run_phase("orig", WORK / "orig")
    res = run_phase("resumable", WORK / "resumable")
    p1 = run_phase("part1", WORK / "split")
    p2 = run_phase("resume", WORK / "split")
    n_before = len(p2["history"])
    again = run_phase("resume", WORK / "split")   # third start in the same directory: must not train again
    checks = []

    def rec(name, ok, ev=None):
        checks.append({"check": name, "pass": bool(ok), "evidence": ev})
        print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -> {ev}"))

    rec("part1 stopped after epoch 2 and wrote resume.pt", p1["stopped_after_epoch_2"] and (WORK / "split/resume.pt").exists())
    rec("resumable (uninterrupted) == A's original fit: every epoch's loss, validation GAUC, best epoch/score",
        orig["history"] == res["history"] and orig["best_epoch"] == res["best_epoch"] and orig["best"] == res["best"],
        {"orig": orig["history"], "resumable": res["history"]})
    rec("resumable (uninterrupted) final weights SHA-256 == original", orig["final_weights_sha256"] == res["final_weights_sha256"])
    rec("resumable best.pth bytes == original best.pth bytes", sha(WORK / "orig/best.pth") == sha(WORK / "resumable/best.pth"))
    rec("interrupted at epoch 2 then resumed in a new process == uninterrupted: every epoch, best epoch/score",
        p2["history"] == res["history"] and p2["best_epoch"] == res["best_epoch"] and p2["best"] == res["best"],
        {"resumed": p2["history"], "uninterrupted": res["history"]})
    rec("resumed final weights SHA-256 == uninterrupted", p2["final_weights_sha256"] == res["final_weights_sha256"])
    rec("resumed best.pth bytes == uninterrupted best.pth bytes", sha(WORK / "split/best.pth") == sha(WORK / "resumable/best.pth"))
    rec("a start after completion returns the finished result without another epoch",
        len(again["history"]) == n_before == EPOCHS and again["best"] == p2["best"])
    events = [json.loads(l) for l in (WORK / "split/resume_events.jsonl").read_text().splitlines()]
    rec("resume events recorded: after epoch 2, then after the finished run",
        [e["resumed_after_epoch"] for e in events] == [2, EPOCHS] and [e["finished_before"] for e in events] == [False, True], events)
    out = {"passed": all(c["pass"] for c in checks), "n_checks": len(checks), "subset": {"users": USERS, "epochs": EPOCHS,
           "train_events": orig["train_events"], "valid_events": orig["valid_events"]}, "checks": checks,
           "epochs_uninterrupted": res["history"]}
    a.out.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str) + "\n")
    print(f"{sum(c['pass'] for c in checks)}/{len(checks)} pass -> {a.out}")
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
