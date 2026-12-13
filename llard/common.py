"""Paths, dataset settings and small helpers shared by every LLaRD stage.

Everything LLaRD generates for a dataset lives under ``data/<dataset>/llard/``,
next to the fixed splits, so the knowledge travels with the data it was
derived from and is never mixed up between datasets:

    data/<dataset>/llard/
        user_map.csv  item_map.csv          string id <-> contiguous int id
        traindata.npy valdata.npy testdata.npy   LLaRD format, {uid: [iid, ...]}
        items.jsonl   train_seq.csv         text and time-ordered history used in prompts
        demographics.csv                    ML-1M only, never read by a prompt by default
        prf_k/usr_prf.pkl itm_prf.pkl       preference knowledge (profile, reasoning, keywords)
        prf_k/usr_emb_np.pkl itm_emb_np.pkl Qwen3-Embedding vectors of that knowledge
        rel_k/uu_data.npy rel_k/aug_traindata.npy   relation knowledge, LLaRD format
        edge_scores.csv                     per training edge: CoT tier + PK cosine
        cache/<stage>.jsonl                 every raw request and response
        failures.jsonl cot_traces.jsonl stats/<stage>.json
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LLARD_DIR = Path(__file__).resolve().parent
PROMPT_DIR = LLARD_DIR / "prompts"

USER, ITEM, RATING, TIME = "user_id", "item_id", "rating", "timestamp"
ID_DTYPE = {USER: str, ITEM: str}

# The generator and the embedder (Hugging Face names, served through vLLM; no weights in this repository).
# The generator is the same model the LLMRec augmentation uses, so both LLM-based methods share it.
LLM_MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"
EMBED_MODEL = "Qwen/Qwen3-Embedding-8B"
SERVED_NAME = "llard-gen"

# Amazon Reviews 2023 item metadata (meta_<Category>.jsonl.gz: titles, categories, descriptions).
AMAZON_META_DIR = Path(os.environ.get("LLARD_AMAZON_META_DIR", ROOT / "data/raw/amazon"))

# Per dataset: the noun used in prompts and where the raw text comes from.
DATASETS = {
    "ml1m": {
        "domain": "movie",
        "domain_plural": "movies",
        "verb": "watched",
        "movies_dat": ROOT / "data/raw/ml-1m/movies.dat",
        "users_dat": ROOT / "data/raw/ml-1m/users.dat",
    },
    "amazon_video_games": {
        "domain": "video game product",
        "domain_plural": "video game products",
        "verb": "purchased",
        "meta": Path(os.environ.get("LLARD_VG_META", AMAZON_META_DIR / "meta_Video_Games.jsonl.gz")),
    },
    "amazon_cds_and_vinyl": {
        "domain": "music album",
        "domain_plural": "music albums",
        "verb": "purchased",
        "meta": AMAZON_META_DIR / "meta_CDs_and_Vinyl.jsonl.gz",
    },
    "amazon_baby_products": {
        "domain": "baby product",
        "domain_plural": "baby products",
        "verb": "purchased",
        "meta": AMAZON_META_DIR / "meta_Baby_Products.jsonl.gz",
    },
}


def data_dir(dataset: str) -> Path:
    return ROOT / "data" / dataset


def kdir(dataset: str) -> Path:
    """The LLaRD knowledge directory of a dataset.

    $LLARD_KDIR renames it (the smoke test uses llard_smoke), so a partial
    --limit run can never leave cache entries that a full run would reuse.
    """
    return data_dir(dataset) / os.environ.get("LLARD_KDIR", "llard")


def require_dataset(dataset: str) -> dict:
    if dataset not in DATASETS:
        raise SystemExit(f"unknown dataset {dataset!r}; known: {sorted(DATASETS)}")
    if not (data_dir(dataset) / "train.csv").exists():
        raise SystemExit(
            f"{data_dir(dataset)} has no train.csv. Build it first with "
            f"src/prepare_data.py or src/prepare_presplit.py (see llard/README.md)."
        )
    return DATASETS[dataset]


def stable_seed(*parts) -> int:
    """A seed derived from the entity, identical across runs and machines."""
    digest = hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:8], 16)


def pload(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def pstore(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as handle:
        pickle.dump(obj, handle)
    os.replace(tmp, path)


def save_npy_dict(obj: dict, path) -> None:
    """Save a {int: list} dict the way LLaRD reads it (np.load(...).tolist())."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, obj, allow_pickle=True)


def load_npy_dict(path) -> dict:
    return np.load(path, allow_pickle=True).tolist()


def load_maps(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = kdir(dataset)
    users = pd.read_csv(d / "user_map.csv", dtype={USER: str})
    items = pd.read_csv(d / "item_map.csv", dtype={ITEM: str})
    return users, items


def load_items(dataset: str) -> dict[int, dict]:
    out = {}
    with open(kdir(dataset) / "items.jsonl", encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            out[int(rec["iid"])] = rec
    return out


def load_train_seq(dataset: str) -> dict[int, list[tuple[int, float]]]:
    """{uid: [(iid, rating), ...]} in time order, oldest first."""
    seq = pd.read_csv(kdir(dataset) / "train_seq.csv")
    out: dict[int, list] = {}
    for uid, iid, rating in seq[["uid", "iid", RATING]].itertuples(index=False):
        out.setdefault(int(uid), []).append((int(iid), float(rating)))
    return out


def write_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_prompt(name: str) -> str:
    return (PROMPT_DIR / "adapted" / name).read_text(encoding="utf-8")


def fill(template: str, cfg: dict) -> str:
    """Substitute the domain placeholders of an adapted prompt."""
    return (
        template.replace("{DOMAIN}", cfg["domain"])
        .replace("{DOMAIN_PLURAL}", cfg["domain_plural"])
        .replace("{VERB_UPPER}", cfg["verb"].upper())
        .replace("{VERB}", cfg["verb"])
    )


def knowledge_text(rec: dict) -> str:
    """F = profile || keywords, the text that is embedded (Sec. 3.1)."""
    keywords = rec.get("keywords") or []
    return f"{rec.get('profile') or ''}\nKeywords: {', '.join(keywords)}".strip()
