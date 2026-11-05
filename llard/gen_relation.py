"""Phase 8: relation knowledge with the user-centric CoT (paper Sec. 3.2).

The four steps run stage-wise (Step 1 for every user, then Step 2 for every
user, ...), and each user's steps form one multi-turn conversation, so the
server's prefix cache reuses the earlier turns.

    step1  Preference ratings: user profile + keywords and the training
           sequence with item keywords -> {item_id: High|Medium|Low}
    step2  Noise identification among the Low items only -> E_noise
    step3  Collaborative enhancement: 2-hop users reached through the user's
           High items (at most --k_users shown) -> E_collab
    step4  Interest exploration: items rated High by those 2-hop users that the
           user has not interacted with (at most --k_items shown) -> E_interest
    export rel_k/uu_data.npy, rel_k/aug_traindata.npy (LLaRD format),
           edge_scores.csv (input of src/interventions/llard_head_drop.py),
           cot_traces.jsonl, stats/relation.json

The head drop uses only Steps 1-2 (through edge_scores.csv). Steps 3-4 are
part of LLaRD's CoT and run in the same conversation, so they are kept for
completeness; their outputs (E_collab, E_interest) feed the original LLaRD
model, not the head drop.

Every returned id is checked against the candidate list the model was shown;
anything else is dropped and counted as a hallucination.

    python llard/gen_relation.py --dataset ml1m
    python llard/gen_relation.py --dataset ml1m --stages step1 step2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    ITEM,
    LLM_MODEL,
    USER,
    fill,
    kdir,
    load_npy_dict,
    load_train_seq,
    pload,
    read_prompt,
    require_dataset,
    save_npy_dict,
    stable_seed,
    write_json,
)
from llm_client import (  # noqa: E402
    MAX_MODEL_LEN,
    Job,
    TokenCounter,
    fit_count,
    in_shard,
    iter_records,
    merge_info,
    run_jobs,
    server_urls,
)

STAGES = ("step1", "step2", "step3", "step4", "export")
LABELS = ("High", "Medium", "Low")
# Removal priority used by the cleaning intervention: lower is removed first.
TIER = {"noise": 0, "Low": 1, "Medium": 2, None: 3, "High": 4}


def picks_schema(field: str, id_field: str, max_items: int) -> dict:
    return {
        "type": "object",
        "properties": {
            field: {
                "type": "array",
                "maxItems": max_items,
                "items": {
                    "type": "object",
                    "properties": {id_field: {"type": "integer"}, "reason": {"type": "string"}},
                    "required": [id_field, "reason"],
                    "additionalProperties": False,
                },
            }
        },
        "required": [field],
        "additionalProperties": False,
    }


def validate_picks(field: str, id_field: str, allowed: set):
    def check(parsed):
        picks, seen, bad = [], set(), 0
        for entry in parsed.get(field, []):
            try:
                x = int(entry[id_field])
            except (KeyError, TypeError, ValueError):
                bad += 1
                continue
            if x not in allowed:
                bad += 1
                continue
            if x not in seen:
                seen.add(x)
                picks.append({"id": x, "reason": str(entry.get("reason", "")).strip()})
        n = len(parsed.get(field, []))
        return picks, {"n_returned": n, "n_hallucinated": bad}
    return check


def step1_schema(shown: list[int]) -> dict:
    keys = [str(i) for i in shown]
    return {
        "type": "object",
        "properties": {
            "User_id": {"type": "integer"},
            "Keywords": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
            "Ratings": {
                "type": "object",
                "properties": {k: {"type": "string", "enum": list(LABELS)} for k in keys},
                "required": keys,
                "additionalProperties": False,
            },
        },
        "required": ["User_id", "Keywords", "Ratings"],
        "additionalProperties": False,
    }


def validate_step1(shown: list[int]):
    allowed = {str(i) for i in shown}

    def check(parsed):
        raw = parsed.get("Ratings", {}) or {}
        ratings = {k: v for k, v in raw.items() if k in allowed and v in LABELS}
        bad = sum(1 for k in raw if k not in allowed)
        if not ratings:
            return None, {"error": "no valid ratings"}
        info = {"n_shown": len(shown), "n_rated": len(ratings), "n_hallucinated": bad,
                "n_missing": len(allowed) - len(ratings)}
        return {"ratings": ratings, "keywords": parsed.get("Keywords", [])[:5]}, info
    return check


class Context:
    """Everything the steps read: histories, knowledge, earlier step results."""

    def __init__(self, args):
        self.ds = args.dataset
        self.cfg = require_dataset(args.dataset)
        self.out = kdir(args.dataset)
        self.seq = load_train_seq(args.dataset)
        self.users = sorted(self.seq)[: args.limit] if args.limit else sorted(self.seq)
        self.train_items = {u: {i for i, _ in h} for u, h in self.seq.items()}
        item_users: dict[int, list[int]] = {}
        for u in sorted(self.seq):
            for i, _ in self.seq[u]:
                item_users.setdefault(i, []).append(u)
        self.item_users = item_users
        self.usr = pload(self.out / "prf_k" / "usr_prf.pkl")
        self.itm = pload(self.out / "prf_k" / "itm_prf.pkl")
        self.args = args
        self._count = None

    def count(self, messages) -> int:
        if self._count is None:
            self._count = TokenCounter(self.args.model_path)
        return self._count(messages)

    def records(self, stage: str) -> dict[int, dict]:
        """{uid: valid cache record} of a finished step, over every shard's cache file."""
        return {int(rec["entity"]): rec for rec in iter_records(self.out, stage) if rec.get("valid")}

    def high(self, step1: dict, u: int) -> list[int]:
        rec = step1.get(u)
        if not rec:
            return []
        return [int(i) for i, v in rec["result"]["ratings"].items() if v == "High"]


def conversation(rec: dict) -> list:
    """The messages of a finished turn followed by the model's own answer."""
    return rec["messages"] + [{"role": "assistant", "content": rec["response"]}]


def run_step1(ctx: Context) -> None:
    a, ds = ctx.args, ctx.ds
    system = fill(read_prompt("cot_step1_system.txt"), ctx.cfg)
    jobs, truncated = [], 0
    for u in ctx.users:
        if not in_shard(u):
            continue
        hist = [i for i, _ in ctx.seq[u]]

        def build(n, u=u, hist=hist):
            shown = hist[-n:]
            content = json.dumps({
                "current_user": u,
                "summarization": ctx.usr[u]["profile"],
                "keywords": ctx.usr[u]["keywords"],
                "history": {str(i): ctx.itm[i]["keywords"] for i in shown},
            }, ensure_ascii=False)
            return [{"role": "system", "content": system}, {"role": "user", "content": content}]

        out_tokens = lambda n: 12 * n + 200  # noqa: E731  room for the ratings JSON
        n_max = min(len(hist), a.step1_max_items)
        n = max(fit_count(lambda k: ctx.count(build(k)) + out_tokens(k), n_max, a.step1_budget), 1)
        shown = hist[-n:]
        truncated += n < len(hist)
        jobs.append(Job(key=f"{ds}/step1/{u}", entity=u, max_tokens=out_tokens(n),
                        schema=step1_schema(shown), validate=validate_step1(shown), messages=build(n),
                        meta={"shown": shown, "n_history": len(hist)}))
    run_jobs(jobs, "step1", ctx.out, server_urls(a.urls), a.concurrency)
    merge_info(ctx.out / "stats" / "step1.json", {
        "truncation": {"max_items": a.step1_max_items, "budget_tokens": a.step1_budget,
                       "users": len(jobs), "users_truncated": truncated,
                       "truncation_rate": truncated / max(len(jobs), 1)},
        **hallucination(ctx.records("step1"), ctx.users),
    })


def run_step2(ctx: Context) -> None:
    a, ds = ctx.args, ctx.ds
    step1 = ctx.records("step1")
    template = read_prompt("cot_step2.txt")
    jobs = []
    for u in ctx.users:
        if not in_shard(u):
            continue
        rec = step1.get(u)
        if not rec:
            continue
        ratings = rec["result"]["ratings"]
        low = [i for i in rec["meta"]["shown"] if ratings.get(str(i)) == "Low"][-a.step2_max_low:]
        if not low:
            continue  # nothing rated Low, so no noise candidates and no call
        text = template.replace("{USER_ID}", str(u)).replace("{LOW_ITEMS}", json.dumps(low))
        messages = conversation(rec) + [{"role": "user", "content": text}]
        jobs.append(Job(key=f"{ds}/step2/{u}", entity=u, max_tokens=60 * len(low) + 200,
                        schema=picks_schema("noise", "item_id", len(low)),
                        validate=validate_picks("noise", "item_id", set(low)), messages=messages,
                        meta={"low": low}))
    run_jobs(jobs, "step2", ctx.out, server_urls(a.urls), a.concurrency)
    merge_info(ctx.out / "stats" / "step2.json", hallucination(ctx.records("step2"), ctx.users))


def prior_turns(u: int, steps: list[dict]) -> list | None:
    """The latest finished turn of this user's conversation."""
    for recs in steps:
        if u in recs:
            return conversation(recs[u])
    return None


def sample(cands: list[int], k: int, *seed_parts) -> list[int]:
    if len(cands) <= k:
        return cands
    rng = np.random.default_rng(stable_seed(*seed_parts))
    return sorted(rng.choice(cands, size=k, replace=False).tolist())


def run_step3(ctx: Context) -> None:
    a, ds = ctx.args, ctx.ds
    step1, step2 = ctx.records("step1"), ctx.records("step2")
    template = read_prompt("cot_step3.txt")
    jobs, n_pool, n_capped = [], [], 0
    for u in ctx.users:
        if not in_shard(u):
            continue
        high = ctx.high(step1, u)
        prior = prior_turns(u, [step2, step1])
        if not high or prior is None:
            continue
        # (v in ctx.usr only matters for a --limit run, where other users have no knowledge)
        pool = sorted({v for i in high for v in ctx.item_users.get(i, []) if v != u and v in ctx.usr})
        if not pool:
            continue
        n_pool.append(len(pool))
        n_capped += len(pool) > a.k_users
        cands = sample(pool, a.k_users, ds, "step3", u)

        def build(n, u=u, cands=cands, prior=prior):
            shown = {str(v): ctx.usr[v]["keywords"] for v in cands[:n]}
            text = (template.replace("{USER_ID}", str(u)).replace("{MAX_USERS}", str(a.max_collab))
                    .replace("{NEIGHBORS}", json.dumps(shown, ensure_ascii=False)))
            return prior + [{"role": "user", "content": text}]

        max_tokens = 200 * a.max_collab + 100
        n = fit_count(lambda k: ctx.count(build(k)) + max_tokens, len(cands), MAX_MODEL_LEN)
        if n == 0:
            continue
        cands = cands[:n]
        jobs.append(Job(key=f"{ds}/step3/{u}", entity=u, max_tokens=max_tokens,
                        schema=picks_schema("similar_users", "user_id", a.max_collab),
                        validate=validate_picks("similar_users", "user_id", set(cands)),
                        messages=build(n), meta={"candidates": cands, "pool_size": len(pool)}))
    run_jobs(jobs, "step3", ctx.out, server_urls(a.urls), a.concurrency)
    merge_info(ctx.out / "stats" / "step3.json", {
        "k_users": a.k_users, "max_collab": a.max_collab,
        "pool_size_mean": float(np.mean(n_pool)) if n_pool else 0.0,
        "users_with_pool_over_k": n_capped,
        **hallucination(ctx.records("step3"), ctx.users),
    })


def run_step4(ctx: Context) -> None:
    a, ds = ctx.args, ctx.ds
    step1, step3 = ctx.records("step1"), ctx.records("step3")
    template = read_prompt("cot_step4.txt")
    jobs, n_pool, n_capped = [], [], 0
    for u in ctx.users:
        if not in_shard(u):
            continue
        rec3 = step3.get(u)
        if not rec3:
            continue
        # Only edges labelled High are kept when walking to the third hop.
        pool = sorted({i for v in rec3["meta"]["candidates"] for i in ctx.high(step1, v)}
                      - ctx.train_items[u])
        if not pool:
            continue
        n_pool.append(len(pool))
        n_capped += len(pool) > a.k_items
        cands = sample(pool, a.k_items, ds, "step4", u)
        prior = conversation(rec3)

        def build(n, u=u, cands=cands, prior=prior):
            shown = {str(i): ctx.itm[i]["keywords"] for i in cands[:n]}
            text = (template.replace("{USER_ID}", str(u)).replace("{MAX_ITEMS}", str(a.max_interest))
                    .replace("{NEIGHBORS}", json.dumps(shown, ensure_ascii=False)))
            return prior + [{"role": "user", "content": text}]

        max_tokens = 200 * a.max_interest + 100
        n = fit_count(lambda k: ctx.count(build(k)) + max_tokens, len(cands), MAX_MODEL_LEN)
        if n == 0:
            continue
        cands = cands[:n]
        jobs.append(Job(key=f"{ds}/step4/{u}", entity=u, max_tokens=max_tokens,
                        schema=picks_schema("interest_items", "item_id", a.max_interest),
                        validate=validate_picks("interest_items", "item_id", set(cands)),
                        messages=build(n), meta={"candidates": cands, "pool_size": len(pool)}))
    run_jobs(jobs, "step4", ctx.out, server_urls(a.urls), a.concurrency)
    merge_info(ctx.out / "stats" / "step4.json", {
        "k_items": a.k_items, "max_interest": a.max_interest,
        "pool_size_mean": float(np.mean(n_pool)) if n_pool else 0.0,
        "users_with_pool_over_k": n_capped,
        **hallucination(ctx.records("step4"), ctx.users),
    })


def hallucination(records: dict, users: list[int]) -> dict:
    """Share of returned ids that were not in the candidate list (over all attempts' final answers)."""
    scope = set(users)
    returned = sum(r["info"].get("n_returned", r["info"].get("n_rated", 0) + r["info"].get("n_hallucinated", 0))
                   for u, r in records.items() if u in scope)
    bad = sum(r["info"].get("n_hallucinated", 0) for u, r in records.items() if u in scope)
    return {"n_users_with_result": sum(1 for u in records if u in scope),
            "ids_returned": int(returned), "ids_hallucinated": int(bad),
            "hallucination_rate": bad / returned if returned else 0.0}


def export(ctx: Context) -> None:
    out = ctx.out
    step1, step2, step3, step4 = (ctx.records(s) for s in ("step1", "step2", "step3", "step4"))
    traindata = load_npy_dict(out / "traindata.npy")
    users_map = pd.read_csv(out / "user_map.csv", dtype={USER: str})
    items_map = pd.read_csv(out / "item_map.csv", dtype={ITEM: str})
    uid2str = dict(zip(users_map["uid"], users_map[USER]))
    iid2str = dict(zip(items_map["iid"], items_map[ITEM]))

    noise = {u: [p["id"] for p in step2[u]["result"]] for u in step2}
    collab = {u: [p["id"] for p in step3[u]["result"]] for u in step3}
    interest = {u: [p["id"] for p in step4[u]["result"]] for u in step4}

    # G_rel = (E \ E_noise) U E_interest on the user-item side, E_collab as
    # user-user edges, exactly the two files LLaRD's loader reads.
    aug, uu = {}, {}
    for u, items in traindata.items():
        drop = set(noise.get(u, []))
        kept = [i for i in items if i not in drop]
        aug[u] = kept + [i for i in interest.get(u, []) if i not in set(items)]
        uu[u] = list(collab.get(u, []))
    save_npy_dict(aug, out / "rel_k" / "aug_traindata.npy")
    save_npy_dict(uu, out / "rel_k" / "uu_data.npy")

    # One row per training edge, for the cleaning intervention and the analysis.
    emb_u = emb_i = None
    if (out / "prf_k" / "usr_emb_np.pkl").exists():
        emb_u, emb_i = pload(out / "prf_k" / "usr_emb_np.pkl"), pload(out / "prf_k" / "itm_emb_np.pkl")
    rows = []
    for u, hist in ctx.seq.items():
        ratings = step1[u]["result"]["ratings"] if u in step1 else {}
        flagged = set(noise.get(u, []))
        for i, _ in hist:
            label = ratings.get(str(i))
            tier = TIER["noise"] if i in flagged else TIER[label]
            rows.append((uid2str[u], iid2str[i], u, i, label or "", int(i in flagged), tier))
    edges = pd.DataFrame(rows, columns=[USER, ITEM, "uid", "iid", "label", "noise", "tier"])
    if emb_u is not None:
        uids, iids = edges["uid"].to_numpy(), edges["iid"].to_numpy()
        cos = np.full(len(edges), np.nan, dtype=np.float32)
        known = uids < len(emb_u)  # all rows except in a --limit run
        rows_known = np.flatnonzero(known)
        for start in range(0, len(rows_known), 200_000):
            sl = rows_known[start:start + 200_000]
            cos[sl] = np.einsum("ij,ij->i", emb_u[uids[sl]], emb_i[iids[sl]])
        edges["cos"] = cos
    else:
        edges["cos"] = np.nan
    edges.to_csv(out / "edge_scores.csv", index=False)

    with open(out / "cot_traces.jsonl", "w", encoding="utf-8") as handle:
        for u in ctx.users:
            trace = {"uid": u, "user_id": uid2str[u]}
            if u in step1:
                trace["step1"] = {"shown": step1[u]["meta"]["shown"], "ratings": step1[u]["result"]["ratings"],
                                  "keywords": step1[u]["result"]["keywords"]}
            if u in step2:
                trace["step2"] = {"low": step2[u]["meta"]["low"], "noise": step2[u]["result"]}
            if u in step3:
                trace["step3"] = {"candidates": step3[u]["meta"]["candidates"], "picked": step3[u]["result"]}
            if u in step4:
                trace["step4"] = {"candidates": step4[u]["meta"]["candidates"], "picked": step4[u]["result"]}
            handle.write(json.dumps(trace, ensure_ascii=False) + "\n")

    n_train = int(sum(len(v) for v in traindata.values()))
    n_noise = int(sum(len(v) for v in noise.values()))
    report = {
        "n_users_in_scope": len(ctx.users),
        "steps_with_result": {"step1": len(step1), "step2": len(step2), "step3": len(step3), "step4": len(step4)},
        "label_counts": edges["label"].replace("", "unrated").value_counts().to_dict(),
        "tier_counts": edges["tier"].value_counts().sort_index().to_dict(),
        "E_noise": n_noise, "E_noise_frac_of_train": n_noise / max(n_train, 1),
        "E_collab": int(sum(len(v) for v in collab.values())),
        "E_interest": int(sum(len(v) for v in interest.values())),
        "aug_traindata_edges": int(sum(len(v) for v in aug.values())), "train_edges": n_train,
        "edge_scores_has_cos": emb_u is not None,
        # Over all users and shards (the per-step stats files may be per shard).
        "hallucination": {s: hallucination(r, ctx.users)
                          for s, r in (("step1", step1), ("step2", step2), ("step3", step3), ("step4", step4))},
    }
    write_json(report, out / "stats" / "relation.json")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    parser.add_argument("--urls", default=None)
    parser.add_argument("--model_path", default=LLM_MODEL)
    parser.add_argument("--concurrency", type=int, default=256, help="in-flight requests per server")
    parser.add_argument("--limit", type=int, default=None, help="first N users only (smoke test)")
    parser.add_argument("--step1_max_items", type=int, default=200, help="most recent items rated in Step 1")
    parser.add_argument("--step1_budget", type=int, default=20000,
                        help="Step 1 prompt + reserved output tokens; leaves room for Steps 2-4 in 32768")
    parser.add_argument("--step2_max_low", type=int, default=100)
    parser.add_argument("--k_users", type=int, default=30, help="2-hop user candidates shown in Step 3")
    parser.add_argument("--k_items", type=int, default=30, help="3-hop item candidates shown in Step 4")
    parser.add_argument("--max_collab", type=int, default=1, help="users picked per user (official prompt: 1)")
    parser.add_argument("--max_interest", type=int, default=1, help="items picked per user (official prompt: 1)")
    args = parser.parse_args()

    ctx = Context(args)
    print(f"{args.dataset}: {len(ctx.users)} users in scope")
    for stage, fn in (("step1", run_step1), ("step2", run_step2), ("step3", run_step3),
                      ("step4", run_step4), ("export", export)):
        if stage in args.stages:
            fn(ctx)


if __name__ == "__main__":
    main()
