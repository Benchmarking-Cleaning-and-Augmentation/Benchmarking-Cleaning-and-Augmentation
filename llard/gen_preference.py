"""Phase 6: preference knowledge (paper Sec. 3.1, Eq. 2-5).

Four LLM stages, run in this order because each reads the previous one:

    item_profile   P_i = LLM(S_i || T_i)          T_i = title || category || description
    user_profile   P_u = LLM(S_u || T_u)          T_u over the user's training items,
                                                  each with its item profile and the rating
    item_keywords  A_i = LLM(S'_i || P_i)
    user_keywords  A_u = LLM(S'_u || P_u)

then ``export`` writes prf_k/usr_prf.pkl and prf_k/itm_prf.pkl in the format
of the LLaRD release ({id: {"profile", "reasoning", ...}}), with the keywords
added under "keywords". Profile and keywords together are the preference
knowledge F that embed.py encodes.

The system prompts are the RLMRec/LLaRD originals with the domain swapped (see
prompts/adapted and docs/deviations.md).

    python llard/gen_preference.py --dataset ml1m                  # all stages
    python llard/gen_preference.py --dataset ml1m --stages item_profile
    python llard/gen_preference.py --dataset ml1m --limit 50       # smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    LLM_MODEL,
    fill,
    kdir,
    load_items,
    load_train_seq,
    pload,
    pstore,
    read_prompt,
    require_dataset,
)
from llm_client import MAX_MODEL_LEN, Job, TokenCounter, fit_count, iter_records, merge_info, run_jobs, server_urls  # noqa: E402

STAGES = ("item_profile", "user_profile", "item_keywords", "user_keywords", "export")

PROFILE_SCHEMA = {
    "type": "object",
    "properties": {"summarization": {"type": "string"}, "reasoning": {"type": "string"}},
    "required": ["summarization", "reasoning"],
    "additionalProperties": False,
}


def keyword_schema(id_field: str, list_field: str) -> dict:
    return {
        "type": "object",
        "properties": {
            id_field: {"type": "integer"},
            list_field: {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 5},
        },
        "required": [id_field, list_field],
        "additionalProperties": False,
    }


def validate_profile(parsed):
    summ = str(parsed.get("summarization", "")).strip()
    if not summ:
        return None, {"error": "empty summarization"}
    return {"profile": summ, "reasoning": str(parsed.get("reasoning", "")).strip()}, {}


def validate_keywords(list_field: str):
    def check(parsed):
        words = [" ".join(str(w).split()) for w in parsed.get(list_field, [])]
        words = [w for w in words if w][:5]
        if not words:
            return None, {"error": "no keywords"}
        return words, {}
    return check


def item_text(rec: dict, dataset: str) -> dict:
    title = rec["title"]
    if rec.get("year"):
        title = f"{title} ({rec['year']})"
    return {
        "title": title or "None",
        "category": rec.get("category") or "None",
        "description": rec.get("description") or "None",
    }


def select(dataset: str, limit: int | None):
    """Users and items in scope; --limit keeps the first N users and their items."""
    seq = load_train_seq(dataset)
    items = load_items(dataset)
    users = sorted(seq)
    if limit:
        users = users[:limit]
        items = {i: items[i] for i in sorted({i for u in users for i, _ in seq[u]})}
    return seq, items, users


def cached_results(dataset: str, stage: str) -> dict[int, object]:
    """{entity: result} of the valid cached records of a stage, over every shard's file."""
    return {int(rec["entity"]): rec["result"] for rec in iter_records(kdir(dataset), stage) if rec.get("valid")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    parser.add_argument("--urls", default=None, help="comma separated, default $LLARD_LLM_URLS")
    parser.add_argument("--model_path", default=LLM_MODEL, help="for the tokenizer used in truncation")
    parser.add_argument("--concurrency", type=int, default=256, help="in-flight requests per server")
    parser.add_argument("--limit", type=int, default=None, help="first N users only (smoke test)")
    parser.add_argument(
        "--user_prompt_tokens", type=int, default=16000,
        help="token budget of a user profile prompt; the oldest training items are dropped first",
    )
    parser.add_argument(
        "--use_sensitive_attrs", action="store_true",
        help="ML-1M only: put gender/age/occupation into the user profile prompt. OFF by default.",
    )
    args = parser.parse_args()

    cfg = require_dataset(args.dataset)
    out = kdir(args.dataset)
    urls = server_urls(args.urls)
    seq, items, users = select(args.dataset, args.limit)
    ds = args.dataset
    print(f"{ds}: {len(users)} users, {len(items)} items in scope; servers {urls}")

    if "item_profile" in args.stages:
        system = fill(read_prompt("item_profile.txt"), cfg)
        jobs = [
            Job(key=f"{ds}/item_profile/{i}", entity=i, max_tokens=1024, schema=PROFILE_SCHEMA,
                validate=validate_profile,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": json.dumps(item_text(rec, ds), ensure_ascii=False)}])
            for i, rec in items.items()
        ]
        run_jobs(jobs, "item_profile", out, urls, args.concurrency)

    if "user_profile" in args.stages:
        item_prf = cached_results(ds, "item_profile")
        system = fill(read_prompt("user_profile.txt"), cfg)
        header = f"{cfg['verb'].upper()} ITEMS: \n"
        demo = None
        if args.use_sensitive_attrs:
            if ds != "ml1m":
                raise SystemExit("--use_sensitive_attrs only applies to ml1m")
            demo = pd.read_csv(out / "demographics.csv").set_index("uid")
        count = TokenCounter(args.model_path)
        budget = min(args.user_prompt_tokens, MAX_MODEL_LEN - 2048)
        jobs, truncated, kept_frac = [], 0, []

        for u in users:
            hist = seq[u]

            def build(n, hist=hist, u=u):
                lines = []
                for iid, rating in hist[-n:]:
                    lines.append(json.dumps({
                        "title": item_text(items[iid], ds)["title"],
                        "description": (item_prf.get(iid) or {}).get("profile", "None"),
                        "rating": f"{rating:g}",
                    }, ensure_ascii=False))
                content = header + "[\n" + "\n".join(lines) + "\n]"
                if demo is not None:
                    row = demo.loc[u]
                    content = (f"USER ATTRIBUTES: gender {row['gender']}, age {row['age_group']}, "
                               f"occupation {row['occupation_name']}\n") + content
                return [{"role": "system", "content": system}, {"role": "user", "content": content}]

            n = max(fit_count(lambda k: count(build(k)), len(hist), budget), 1)
            messages = build(n)
            truncated += n < len(hist)
            kept_frac.append(n / len(hist))
            jobs.append(Job(key=f"{ds}/user_profile/{u}", entity=u, max_tokens=3072, schema=PROFILE_SCHEMA,
                            validate=validate_profile, messages=messages,
                            meta={"n_items_shown": n, "n_items_train": len(hist)}))
        run_jobs(jobs, "user_profile", out, urls, args.concurrency)
        merge_info(out / "stats" / "user_profile.json", {
            "truncation": {"budget_tokens": budget, "users_truncated": truncated,
                           "truncation_rate": truncated / max(len(users), 1),
                           "mean_fraction_of_history_shown": sum(kept_frac) / max(len(kept_frac), 1)},
            "use_sensitive_attrs": bool(args.use_sensitive_attrs),
        })

    if "item_keywords" in args.stages:
        item_prf = cached_results(ds, "item_profile")
        system = read_prompt("item_keywords.txt")
        jobs = [
            Job(key=f"{ds}/item_keywords/{i}", entity=i, max_tokens=256,
                schema=keyword_schema("Item_index", "Attributes"), validate=validate_keywords("Attributes"),
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": json.dumps(
                              {"item_index": i, "profile": item_prf[i]["profile"]}, ensure_ascii=False)}])
            for i in items if i in item_prf
        ]
        run_jobs(jobs, "item_keywords", out, urls, args.concurrency)

    if "user_keywords" in args.stages:
        user_prf = cached_results(ds, "user_profile")
        system = fill(read_prompt("user_keywords.txt"), cfg)
        jobs = [
            Job(key=f"{ds}/user_keywords/{u}", entity=u, max_tokens=256,
                schema=keyword_schema("User_index", "Keywords"), validate=validate_keywords("Keywords"),
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": json.dumps(
                              {"user_index": u, "profile": user_prf[u]["profile"]}, ensure_ascii=False)}])
            for u in users if u in user_prf
        ]
        run_jobs(jobs, "user_keywords", out, urls, args.concurrency)

    if "export" in args.stages:
        # Every catalogue item is exported (with a counted fallback if it has no
        # profile), so item ids are always 0..n-1 even after a --limit run.
        export(ds, out, users, load_items(ds), seq)


def export(ds: str, out: Path, users, items, seq) -> None:
    """Write the LLaRD pickles. Entities whose generation failed get a fallback, counted."""
    item_prf, item_kw = cached_results(ds, "item_profile"), cached_results(ds, "item_keywords")
    user_prf, user_kw = cached_results(ds, "user_profile"), cached_results(ds, "user_keywords")

    itm, fb_items = {}, 0
    for i, rec in items.items():
        p = item_prf.get(i)
        if p is None:
            fb_items += 1
            p = {"profile": f"{rec['title']}. {rec.get('category', '')}".strip(), "reasoning": "fallback"}
        itm[i] = {**p, "keywords": item_kw.get(i) or []}

    usr, fb_users = {}, 0
    for u in users:
        p = user_prf.get(u)
        if p is None:
            fb_users += 1
            titles = "; ".join(items[i]["title"] for i, _ in seq[u][-10:])
            p = {"profile": f"Recently {titles}", "reasoning": "fallback"}
        usr[u] = {**p, "keywords": user_kw.get(u) or []}

    # Rewrite only on change: knowledge.sbatch re-embeds when usr_prf.pkl is
    # newer than the embeddings, so an identical rewrite on resume would redo
    # the whole embedding stage for nothing.
    for obj, name in ((usr, "usr_prf.pkl"), (itm, "itm_prf.pkl")):
        path = out / "prf_k" / name
        if not (path.exists() and pload(path) == obj):
            pstore(obj, path)
    report = {
        "n_users": len(usr), "n_items": len(itm),
        "user_profile_fallbacks": fb_users, "item_profile_fallbacks": fb_items,
        "users_without_keywords": sum(not r["keywords"] for r in usr.values()),
        "items_without_keywords": sum(not r["keywords"] for r in itm.values()),
    }
    merge_info(out / "stats" / "preference_export.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
