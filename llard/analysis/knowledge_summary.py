"""Summarise knowledge generation: throughput, wall-clock, truncation, hallucination.

Reads data/<dataset>/llard/stats/*.json written by the stages and prints a
Markdown section per dataset, ready for summary.md / the report.

    python llard/analysis/knowledge_summary.py --datasets ml1m amazon_video_games \
        --out llard/docs/summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LLM_STAGES = ("item_profile", "user_profile", "item_keywords", "user_keywords", "step1", "step2", "step3", "step4")


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def section(dataset: str) -> list[str]:
    stats = ROOT / "data" / dataset / "llard" / "stats"
    lines = [f"## {dataset}", "",
             "| stage | jobs | ok | failed | retried | prompt tok | gen tok | wall (min) | gen tok/s | total tok/s | truncation | hallucination |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for stage in LLM_STAGES:
        s = load(stats / f"{stage}.json")
        if not s:
            continue
        runs = [r for r in s.get("runs", []) if "wall_seconds" in r]
        wall = sum(r["wall_seconds"] for r in runs)
        ptok = sum(r.get("prompt_tokens", 0) for r in runs)
        gtok = sum(r.get("completion_tokens", 0) for r in runs)
        last = s["runs"][-1] if s.get("runs") else {}
        trunc = s.get("truncation", {}).get("truncation_rate")
        hall = s.get("hallucination_rate")
        lines.append(
            f"| {stage} | {last.get('n_jobs', '')} | {sum(r.get('n_ok', 0) for r in s.get('runs', []))} "
            f"| {sum(r.get('n_failed', 0) for r in s.get('runs', []))} | {sum(r.get('n_retried', 0) for r in s.get('runs', []))} "
            f"| {ptok:,} | {gtok:,} | {wall / 60:.1f} | {gtok / wall if wall else 0:.0f} "
            f"| {(ptok + gtok) / wall if wall else 0:.0f} | {'' if trunc is None else f'{trunc:.2%}'} "
            f"| {'' if hall is None else f'{hall:.2%}'} |"
        )
    emb = load(stats / "embed.json")
    if emb:
        lines += ["", f"Embedding: `{emb['model']}`, dim {emb['dim']}, {emb['n_users']} users + {emb['n_items']} items "
                      f"on {emb['n_gpus']} GPU(s), {emb['wall_seconds'] / 60:.1f} min."]
    rel = load(stats / "relation.json")
    if rel:
        lines += ["", "Relation knowledge: "
                  f"E_noise {rel['E_noise']:,} ({rel['E_noise_frac_of_train']:.2%} of training edges), "
                  f"E_collab {rel['E_collab']:,}, E_interest {rel['E_interest']:,}; "
                  f"Step 1 labels {rel['label_counts']}."]
    for name in ("step3", "step4"):
        s = load(stats / f"{name}.json")
        if s:
            k = s.get("k_users", s.get("k_items"))
            lines.append(f"- {name}: K = {k}, mean candidate pool {s.get('pool_size_mean', 0):.1f}, "
                         f"users whose pool exceeded K: {s.get('users_with_pool_over_k', 0)}")
    return lines + [""]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["ml1m", "amazon_video_games"])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    lines = ["# Knowledge generation summary", ""]
    for ds in args.datasets:
        lines += section(ds)
    text = "\n".join(lines)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
