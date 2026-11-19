"""Resumable twin of A's train.fit for SASRec, used only by L's seed-extension runner.

The locked fit() has no resume, and a container restart (three so far) throws
away hours of training. This copy of the SASRec path is line for line the same
loop; the only additions are

  * after every epoch the complete training state is written to run/resume.pt
    (model, optimizer, numpy Generator, torch, numpy-global and python RNG
    states, history, best score, non-improvement counter), atomically;
  * on start, if run/resume.pt exists the state is restored and the loop
    continues at the next epoch.

Dropout draws from torch's global RNG and the epoch shuffle from the numpy
Generator, so restoring those states makes a resumed run bit-identical to an
uninterrupted one. verification/session_L/resume_equivalence.py checks exactly
that, in separate processes, against both this function uninterrupted and A's
original fit. Nothing here touches a locked file.
"""

from __future__ import annotations

import json
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import train as A_train
from common import csv
from evaluation import response_metrics
from models import Scorer, SequenceExamples


class StopForTest(Exception):
    """Raised by tests right after the state of epoch `_stop_after` has been saved."""


def _save_state(run: Path, state: dict) -> None:
    tmp = run / "resume.pt.tmp"
    with tmp.open("wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, run / "resume.pt")


def fit_resumable(model, name, train, valid, nusers, nitems, c, run, smoke=False, _stop_after=None):
    if name != "SASRec":
        return A_train.fit(model, name, train, valid, nusers, nitems, c, run, smoke)
    run = Path(run)
    rng = np.random.default_rng(c["seed"])
    optimizer = torch.optim.Adam(model.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"])
    seq = SequenceExamples(train, c["MAX_ITEM_LIST_LENGTH"])
    n = len(seq)
    if not n:
        raise ValueError("no training examples")
    best = float("-inf")
    stale = 0
    best_epoch = None
    history: list = []
    supported = response_metrics(valid, np.zeros(len(valid)))
    if supported["auc_users"] == 0:
        raise ValueError("no supported GAUC validation users")
    epochs = 2 if smoke else c["epochs"]
    start_epoch = 1
    finished = False

    state_file = run / "resume.pt"
    if state_file.exists():
        with state_file.open("rb") as f:
            st = pickle.load(f)       # our own file, written by this function
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        np.random.set_state(st["np_rng"])
        random.setstate(st["py_rng"])
        best, stale, best_epoch, history, finished = st["best"], st["stale"], st["best_epoch"], st["history"], st["finished"]
        start_epoch = st["epoch"] + 1
        with (run / "resume_events.jsonl").open("a") as f:
            f.write(json.dumps({"resumed_after_epoch": st["epoch"], "finished_before": finished, "time": time.time()}) + "\n")
        print(json.dumps({"resumed_after_epoch": st["epoch"]}), flush=True)
        if finished:
            return best_epoch, best, history

    for epoch in range(start_epoch, epochs + 1):
        start = time.perf_counter()
        model.train()
        loss_sum = 0.0
        order = rng.permutation(n)
        for offset in range(0, n, c["train_batch_size"]):
            idx = order[offset:offset + c["train_batch_size"]]
            batch = seq.batch(idx, c["device"])
            optimizer.zero_grad(set_to_none=True)
            loss = model.calculate_loss(batch)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(idx)
        row = {"epoch": epoch, "train_seconds": time.perf_counter() - start, "loss": loss_sum / n}
        if smoke or epoch % c["eval_step"] == 0:
            start = time.perf_counter()
            scorer = Scorer(model, name, train, nusers, c)
            metrics = response_metrics(valid, scorer.events(valid))
            score = metrics["user_weighted_auc"]
            row.update(valid_gauc=score, validation_seconds=time.perf_counter() - start)
            if score is None:
                raise ValueError("undefined validation GAUC")
            if score > best:
                best = score
                stale = 0
                best_epoch = epoch
                torch.save({"state_dict": model.state_dict(), "epoch": epoch, "valid_gauc": best, "config": c}, run / "best.pth")
            else:
                stale += 1
            row["consecutive_nonimprovements"] = stale
        history.append(row)
        csv(pd.DataFrame(history), run / "epochs.csv")
        print(json.dumps(row), flush=True)
        done = stale >= c["nonimprovement_limit"] or epoch == epochs
        _save_state(run, {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                          "np_rng": np.random.get_state(), "py_rng": random.getstate(),
                          "best": best, "stale": stale, "best_epoch": best_epoch, "history": history, "finished": done})
        if _stop_after is not None and epoch == _stop_after:
            raise StopForTest(epoch)
        if stale >= c["nonimprovement_limit"]:
            break
    return best_epoch, best, history
