"""Turn a prepared benchmark dataset into LLaRD inputs.

Reads only what the benchmark pipeline already fixed (``data/<dataset>/train.csv``,
``valid.csv``, ``test.csv``, ``item_stats.csv``) plus the raw item text, and
writes the LLaRD side of the dataset into ``data/<dataset>/llard/``.

The splits are NOT re-made. Every condition in the study is scored on the same
valid/test files, so LLaRD inherits them as they are and only remaps the string
ids to the contiguous integers its code indexes with.

Text fields (paper Eq. 2 and 3):
    item  T_i = title || category || description
    user  T_u = item title || item description || user comment, over TRAINING
          interactions only. Neither dataset ships review text here, so the
          comment slot carries the user's explicit rating (see llard/README.md).

    python llard/prepare.py --dataset ml1m
    python llard/prepare.py --dataset amazon_video_games
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    ID_DTYPE,
    ITEM,
    RATING,
    TIME,
    USER,
    data_dir,
    kdir,
    require_dataset,
    save_npy_dict,
    write_json,
)

DESC_CHARS = 1500  # item descriptions are cut here, deterministically

ML_AGE = {
    1: "Under 18", 18: "18-24", 25: "25-34", 35: "35-44",
    45: "45-49", 50: "50-55", 56: "56+",
}
ML_OCC = [
    "other", "academic/educator", "artist", "clerical/admin", "college/grad student",
    "customer service", "doctor/health care", "executive/managerial", "farmer",
    "homemaker", "K-12 student", "lawyer", "programmer", "retired", "sales/marketing",
    "scientist", "self-employed", "technician/engineer", "tradesman/craftsman",
    "unemployed", "writer",
]


def clean(text) -> str:
    return " ".join(str(text).split()) if text else ""


def ml1m_items(cfg: dict, catalogue: set) -> dict:
    movies = pd.read_csv(
        cfg["movies_dat"], sep="::", engine="python", header=None,
        names=["movie_id", "title", "genres"], encoding="latin-1", dtype=str,
    )
    out = {}
    for movie_id, title, genres in movies.itertuples(index=False):
        if movie_id not in catalogue:
            continue
        match = re.search(r"\((\d{4})\)\s*$", title)
        out[movie_id] = {
            "title": re.sub(r"\s*\(\d{4}\)\s*$", "", title).strip(),
            "year": match.group(1) if match else "",
            "category": genres.replace("|", ", "),
            "description": "",
        }
    return out


def amazon_items(cfg: dict, catalogue: set) -> dict:
    out = {}
    with gzip.open(cfg["meta"], "rt", encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            asin = rec.get("parent_asin")
            if asin not in catalogue:
                continue
            categories = [c for c in rec.get("categories") or [] if c]
            description = clean(" ".join(rec.get("description") or []))
            if not description:
                # Many listings keep their prose in the bullet features instead.
                description = clean(" ".join(rec.get("features") or []))
            out[asin] = {
                "title": clean(rec.get("title")),
                "year": "",
                "category": " > ".join(categories) or clean(rec.get("main_category")),
                "description": description[:DESC_CHARS],
                "store": clean(rec.get("store")),
            }
    return out


def ml1m_demographics(cfg: dict, user_map: pd.DataFrame) -> pd.DataFrame:
    users = pd.read_csv(
        cfg["users_dat"], sep="::", engine="python", header=None,
        names=[USER, "gender", "age", "occupation", "zip"], dtype=str,
    )
    users["age_group"] = users["age"].astype(int).map(ML_AGE)
    users["occupation_name"] = users["occupation"].astype(int).map(lambda k: ML_OCC[k])
    users = user_map.merge(users, on=USER, how="left")
    missing = users["gender"].isna().sum()
    if missing:
        raise SystemExit(f"{missing} users have no row in users.dat")
    return users[[USER, "uid", "gender", "age", "age_group", "occupation", "occupation_name"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    cfg = require_dataset(args.dataset)
    src, out = data_dir(args.dataset), kdir(args.dataset)
    out.mkdir(parents=True, exist_ok=True)

    splits = {s: pd.read_csv(src / f"{s}.csv", dtype=ID_DTYPE) for s in ("train", "valid", "test")}
    stats = pd.read_csv(src / "item_stats.csv", dtype=ID_DTYPE)

    # Items follow the catalogue order of item_stats.csv (popularity rank), users
    # sorted as strings. Both maps are saved, and everything downstream that
    # talks to the benchmark pipeline converts back through them.
    item_map = pd.DataFrame({ITEM: stats[ITEM].tolist()})
    item_map["iid"] = range(len(item_map))
    all_users = sorted(set().union(*(set(f[USER]) for f in splits.values())))
    user_map = pd.DataFrame({USER: all_users, "uid": range(len(all_users))})
    item_map.to_csv(out / "item_map.csv", index=False)
    user_map.to_csv(out / "user_map.csv", index=False)

    u2id = dict(zip(user_map[USER], user_map["uid"]))
    i2id = dict(zip(item_map[ITEM], item_map["iid"]))

    def to_dict(frame: pd.DataFrame) -> dict:
        frame = frame.sort_values([USER, TIME], kind="mergesort")
        result: dict[int, list[int]] = {}
        for user, item in frame[[USER, ITEM]].itertuples(index=False):
            items = result.setdefault(u2id[user], [])
            if i2id[item] not in items:
                items.append(i2id[item])
        return result

    # LLaRD's loader calls these traindata / testdata; valdata is ours. The
    # original code early-stops on testdata, which this project does not do.
    for name, split in (("traindata", "train"), ("valdata", "valid"), ("testdata", "test")):
        save_npy_dict(to_dict(splits[split]), out / f"{name}.npy")

    train = splits["train"].copy()
    train["uid"] = train[USER].map(u2id)
    train["iid"] = train[ITEM].map(i2id)
    train = train.sort_values(["uid", TIME, "iid"], kind="mergesort")
    train[["uid", "iid", RATING, TIME, USER, ITEM]].to_csv(out / "train_seq.csv", index=False)

    catalogue = set(item_map[ITEM])
    texts = ml1m_items(cfg, catalogue) if args.dataset == "ml1m" else amazon_items(cfg, catalogue)
    no_text = 0
    with open(out / "items.jsonl", "w", encoding="utf-8") as handle:
        for item, iid in zip(item_map[ITEM], item_map["iid"]):
            rec = texts.get(item)
            if rec is None or not rec["title"]:
                no_text += 1
                rec = {"title": "None", "year": "", "category": "", "description": ""}
            handle.write(json.dumps({"iid": int(iid), ITEM: item, **rec}, ensure_ascii=False) + "\n")

    report = {
        "dataset": args.dataset,
        "n_users": len(user_map),
        "n_items": len(item_map),
        "n_train_rows": len(splits["train"]),
        "n_train_pairs": int(sum(len(v) for v in to_dict(splits["train"]).values())),
        "n_valid_rows": len(splits["valid"]),
        "n_test_rows": len(splits["test"]),
        "items_without_text": no_text,
        "items_without_description": sum(1 for r in texts.values() if not r["description"]),
    }

    if args.dataset == "ml1m":
        # A side file for the group analysis only. No prompt reads it unless a
        # stage is run with --use_sensitive_attrs.
        demo = ml1m_demographics(cfg, user_map)
        demo.to_csv(out / "demographics.csv", index=False)
        report["demographics"] = {
            "gender": demo["gender"].value_counts().to_dict(),
            "age_group": demo["age_group"].value_counts().to_dict(),
        }

    write_json(report, out / "stats" / "prepare.json")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
