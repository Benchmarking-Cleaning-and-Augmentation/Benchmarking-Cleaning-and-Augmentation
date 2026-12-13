"""Async client for the local vLLM servers, with a resumable request cache.

Every stage that talks to the LLM builds a list of ``Job``s and hands them to
``run_jobs``. This module is the only place that sends a request, so the rules
below hold for every stage:

* Each job has a key ``<dataset>/<stage>/<entity>``. A job whose key already has
  a valid record in ``cache/<stage>.jsonl`` is not sent again, so any stage can
  be killed and restarted.
* Every raw request (the full message list) and response is appended to that
  cache, including the attempts that failed validation.
* Jobs are sharded over the servers by ``entity % n_servers`` and each server
  has its own bound on in-flight requests.
* Sampling follows the Qwen non-thinking recommendation (temperature 0.7,
  top_p 0.8, top_k 20) with thinking switched off in the chat template, and a
  seed derived from the key and the attempt number.
* Stages that expect JSON pass a JSON schema, enforced server side. A response
  that does not parse or does not validate is retried up to ``max_retries``
  times with a new seed, then the job goes to ``failures.jsonl``.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import SERVED_NAME, stable_seed, write_json  # noqa: E402

MAX_MODEL_LEN = 32768
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}


@dataclass
class Job:
    key: str
    entity: int
    messages: list
    max_tokens: int
    schema: dict | None = None
    # parsed JSON -> (result or None when unusable, info dict for statistics)
    validate: Callable[[Any], tuple[Any, dict]] | None = None
    meta: dict = field(default_factory=dict)


def server_urls(arg: str | None = None) -> list[str]:
    raw = arg or os.environ.get("LLARD_LLM_URLS", "http://127.0.0.1:8000/v1")
    return [u.strip() for u in raw.split(",") if u.strip()]


def shard_spec() -> tuple[int, int] | None:
    """$LLARD_SHARD="k/K": this process handles the entities with id % K == k.

    Set by the caller to split the users over several independent processes
    (for example one per GPU, each with its own server). Unset means this
    process handles every entity.
    """
    raw = os.environ.get("LLARD_SHARD")
    if not raw:
        return None
    k, n = (int(x) for x in raw.split("/"))
    return k, n


def shard_suffix() -> str:
    spec = shard_spec()
    return f".s{spec[0]}" if spec else ""


def in_shard(entity: int) -> bool:
    spec = shard_spec()
    return spec is None or entity % spec[1] == spec[0]


def cache_files(kdir: Path, stage: str) -> list[Path]:
    """Every cache file of a stage: the unsharded one and one per shard."""
    folder = Path(kdir) / "cache"
    return [p for p in [folder / f"{stage}.jsonl", *sorted(folder.glob(f"{stage}.s*.jsonl"))] if p.exists()]


def iter_records(kdir: Path, stage: str):
    for path in cache_files(kdir, stage):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut off by a killed job


def with_shard(path: Path) -> Path:
    """stats/step1.json -> stats/step1.s3.json inside a shard, so shards never write the same file."""
    path = Path(path)
    return path.with_name(path.stem + shard_suffix() + path.suffix)


class Cache:
    """Append-only JSONL of every attempt. The last valid record per key wins.

    Reads every shard's file of the stage, writes only this process's own
    (``<stage>.jsonl``, or ``<stage>.s<k>.jsonl`` inside a shard), so parallel
    shard processes never append to the same file.
    """

    def __init__(self, path: Path):
        path = Path(path)
        stage = path.stem
        self.path = path.with_name(stage + shard_suffix() + path.suffix)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.valid: dict[str, dict] = {}
        for rec in iter_records(path.parent.parent, stage):
            if rec.get("valid"):
                self.valid[rec["key"]] = rec
        self._handle = open(self.path, "a", encoding="utf-8")

    def append(self, rec: dict) -> None:
        self._handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._handle.flush()
        if rec.get("valid"):
            self.valid[rec["key"]] = rec

    def close(self) -> None:
        self._handle.close()


class TokenCounter:
    """Counts prompt tokens exactly as the server will see them."""

    def __init__(self, model_path: str):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_path)

    def __call__(self, messages: list) -> int:
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return len(self.tok.encode(text, add_special_tokens=False))


def fit_count(cost: Callable[[int], int], n_max: int, budget: int) -> int:
    """Largest n <= n_max with cost(n) <= budget, by binary search; 0 if none.

    ``cost(n)`` is the token count (prompt plus reserved output) when the n
    most recent entries are shown, so truncation always drops the oldest ones
    first and is deterministic.
    """
    if n_max <= 0 or cost(n_max) <= budget:
        return max(n_max, 0)
    lo, hi = 0, n_max  # lo fits (or is 0), hi does not
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if cost(mid) <= budget:
            lo = mid
        else:
            hi = mid
    return lo


async def _attempt(client, job: Job, seed: int):
    kwargs = dict(
        model=SERVED_NAME,
        messages=job.messages,
        max_tokens=job.max_tokens,
        temperature=SAMPLING["temperature"],
        top_p=SAMPLING["top_p"],
        seed=seed,
        extra_body={
            "top_k": SAMPLING["top_k"],
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    if job.schema is not None:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "output", "schema": job.schema, "strict": True},
        }
    resp = await client.chat.completions.create(**kwargs)
    choice = resp.choices[0]
    usage = resp.usage
    return (
        choice.message.content or "",
        choice.finish_reason,
        (usage.prompt_tokens if usage else 0),
        (usage.completion_tokens if usage else 0),
    )


def run_jobs(
    jobs: list[Job],
    stage: str,
    kdir: Path,
    urls: list[str] | None = None,
    concurrency: int = 64,
    max_retries: int = 3,
    timeout: float = 900.0,
    progress_every: int = 500,
) -> dict[str, dict]:
    """Run every job not already cached. Returns {key: valid record}."""
    jobs = [j for j in jobs if in_shard(j.entity)]
    cache = Cache(kdir / "cache" / f"{stage}.jsonl")
    todo = [j for j in jobs if j.key not in cache.valid]
    print(f"[{stage}{shard_suffix()}] {len(jobs)} jobs, {len(jobs) - len(todo)} cached, {len(todo)} to run", flush=True)
    stats = {
        "stage": stage, "n_jobs": len(jobs), "n_cached": len(jobs) - len(todo),
        "n_ok": 0, "n_failed": 0, "n_retried": 0, "prompt_tokens": 0,
        "completion_tokens": 0, "finish_length": 0,
    }
    if todo:
        stats.update(asyncio.run(_run_all(todo, stage, kdir, cache, server_urls(None) if urls is None else urls,
                                          concurrency, max_retries, timeout, progress_every)))
    cache.close()
    _merge_stats(kdir / "stats" / f"{stage}.json", stats)
    return {j.key: cache.valid[j.key] for j in jobs if j.key in cache.valid}


async def _run_all(todo, stage, kdir, cache, urls, concurrency, max_retries, timeout, progress_every):
    from openai import AsyncOpenAI

    clients = [AsyncOpenAI(base_url=u, api_key="EMPTY", timeout=timeout, max_retries=0) for u in urls]
    sems = [asyncio.Semaphore(concurrency) for _ in urls]
    failures = open(kdir / f"failures{shard_suffix()}.jsonl", "a", encoding="utf-8")
    acc = {"n_ok": 0, "n_failed": 0, "n_retried": 0, "prompt_tokens": 0,
           "completion_tokens": 0, "finish_length": 0}
    t0 = time.time()
    done = 0

    async def one(job: Job):
        nonlocal done
        shard = job.entity % len(urls)
        last_error = None
        async with sems[shard]:
            for attempt in range(max_retries + 1):
                seed = stable_seed(job.key, attempt)
                rec = {"key": job.key, "stage": stage, "entity": job.entity, "attempt": attempt,
                       "seed": seed, "server": urls[shard], "messages": job.messages,
                       "schema": job.schema is not None, "meta": job.meta}
                t = time.time()
                try:
                    text, finish, ptok, ctok = await _attempt(clients[shard], job, seed)
                except Exception as exc:  # network errors, server restarts, 400s
                    last_error = f"{type(exc).__name__}: {exc}"
                    rec.update(valid=False, error=last_error)
                    cache.append(rec)
                    await asyncio.sleep(min(30, 2 ** attempt))
                    continue
                acc["prompt_tokens"] += ptok
                acc["completion_tokens"] += ctok
                acc["finish_length"] += finish == "length"
                rec.update(response=text, finish_reason=finish, prompt_tokens=ptok,
                           completion_tokens=ctok, latency=round(time.time() - t, 3))
                try:
                    parsed = json.loads(text) if job.schema is not None else text
                    result, info = job.validate(parsed) if job.validate else (parsed, {})
                except Exception as exc:
                    result, info = None, {"error": f"{type(exc).__name__}: {exc}"}
                rec.update(valid=result is not None, result=result, info=info)
                cache.append(rec)
                if result is not None:
                    acc["n_ok"] += 1
                    acc["n_retried"] += attempt > 0
                    break
                last_error = info.get("error", "validation failed")
            else:
                acc["n_failed"] += 1
                failures.write(json.dumps({"key": job.key, "stage": stage, "entity": job.entity,
                                           "error": last_error, "time": time.time()}) + "\n")
                failures.flush()
        done += 1
        if done % progress_every == 0 or done == len(todo):
            elapsed = time.time() - t0
            print(f"[{stage}] {done}/{len(todo)} done, {acc['n_failed']} failed, "
                  f"{acc['completion_tokens'] / max(elapsed, 1e-9):.0f} gen tok/s, "
                  f"{elapsed / 60:.1f} min", flush=True)

    await asyncio.gather(*(one(j) for j in todo))
    failures.close()
    elapsed = time.time() - t0
    acc["wall_seconds"] = round(elapsed, 1)
    acc["gen_tokens_per_s"] = round(acc["completion_tokens"] / max(elapsed, 1e-9), 1)
    acc["total_tokens_per_s"] = round((acc["prompt_tokens"] + acc["completion_tokens"]) / max(elapsed, 1e-9), 1)
    acc["n_servers"] = len(urls)
    acc["concurrency_per_server"] = concurrency
    return acc


def _merge_stats(path: Path, run: dict) -> None:
    """Keep one entry per invocation so resumed stages still add up."""
    path = with_shard(path)
    old = json.loads(path.read_text()) if path.exists() else {"runs": []}
    old["runs"].append({**run, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    write_json(old, path)


def merge_info(path: Path, extra: dict) -> None:
    """Attach stage specific numbers (truncation, hallucination) to the stats file."""
    path = with_shard(path)
    old = json.loads(path.read_text()) if path.exists() else {"runs": []}
    old.update(extra)
    write_json(old, path)
