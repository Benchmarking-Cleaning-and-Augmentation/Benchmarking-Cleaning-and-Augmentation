"""Measure how much real ordering a dataset's timestamps carry.

A sequential model such as SASRec assumes a user's interactions arrived in a
meaningful order. MovieLens timestamps record when a rating was *entered*, not
when the film was watched, and a user who joins and rates eighty films in one
sitting produces eighty interactions whose order is whatever the page happened
to list. Amazon's ratings-only files are worse in one specific way: their
timestamps have day resolution, so everything a user reviewed on the same day
is tied.

Run this before deciding whether a sequential backbone is worth adding, and
quote the numbers in the paper when it is.

    python check_temporal_signal.py --data data/ml1m

What the numbers mean
---------------------
**Tied share.** The fraction of consecutive pairs in a user's history that share
a timestamp. Those pairs carry no ordering at all; their order comes from the
file. A high share means most of what a sequential model would learn as "next"
is an artefact.

**Distinct timestamps per user.** A user with forty interactions spread over
thirty timestamps has a real history. The same user with three timestamps rated
everything in three sittings, and the within-sitting order is noise.

**Burst share.** The fraction of interactions that sit in a run of five or more
sharing one timestamp. This is the part of the data a sequential model would be
most confidently wrong about.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

USER = "user_id"
ITEM = "item_id"
TIME = "timestamp"
ID_DTYPE = {"user_id": str, "item_id": str}


def describe(frame: pd.DataFrame, burst_min: int = 5) -> dict:
    frame = frame.sort_values([USER, TIME], kind="mergesort")

    tied_pairs = 0
    total_pairs = 0
    distinct_per_user = []
    interactions_per_user = []
    burst_interactions = 0

    for _, group in frame.groupby(USER, sort=False):
        times = group[TIME].to_numpy()
        n = len(times)
        interactions_per_user.append(n)
        distinct_per_user.append(len(np.unique(times)))
        if n > 1:
            tied_pairs += int((np.diff(times) == 0).sum())
            total_pairs += n - 1

        # runs of identical timestamps
        if n:
            _, counts = np.unique(times, return_counts=True)
            burst_interactions += int(counts[counts >= burst_min].sum())

    distinct = np.array(distinct_per_user)
    sizes = np.array(interactions_per_user)
    return {
        "n_users": int(len(sizes)),
        "n_interactions": int(sizes.sum()),
        "tied_consecutive_share": float(tied_pairs / total_pairs) if total_pairs else 0.0,
        "distinct_timestamps_per_user_median": float(np.median(distinct)),
        "interactions_per_user_median": float(np.median(sizes)),
        "distinct_over_interactions_median": float(np.median(distinct / sizes)),
        "burst_share": float(burst_interactions / sizes.sum()) if sizes.sum() else 0.0,
        "burst_min": burst_min,
    }


def verdict(stats: dict) -> str:
    tied = stats["tied_consecutive_share"]
    ratio = stats["distinct_over_interactions_median"]
    if tied < 0.1 and ratio > 0.8:
        return (
            "순서 신호가 뚜렷합니다. 시퀀셜 백본을 붙일 가치가 있습니다."
        )
    if tied < 0.3 and ratio > 0.5:
        return (
            "순서 신호가 어느 정도 있습니다. 시퀀셜 백본이 의미는 있으나, "
            "동점 비율을 논문의 한계로 적어두는 편이 좋습니다."
        )
    return (
        "순서 신호가 약합니다. 시퀀셜 모델이 학습하는 '다음 아이템'의 상당 부분이 "
        "파일 순서에서 온 인위적인 것입니다. 시퀀셜 백본을 추가하기 전에 그만한 "
        "가치가 있는지 다시 보세요."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="directory produced by prepare_data.py")
    parser.add_argument("--burst_min", type=int, default=5)
    args = parser.parse_args()

    data_dir = Path(args.data)
    frames = []
    for name in ("train", "valid", "test"):
        path = data_dir / f"{name}.csv"
        if path.exists():
            frames.append(pd.read_csv(path, dtype=ID_DTYPE))
    if not frames:
        raise SystemExit(f"no split files found in {data_dir}")
    full = pd.concat(frames, ignore_index=True)

    stats = describe(full, burst_min=args.burst_min)

    print(f"{data_dir}  ({stats['n_users']:,}명, 상호작용 {stats['n_interactions']:,}개)\n")
    print(f"  연속한 두 상호작용이 같은 타임스탬프인 비율   "
          f"{stats['tied_consecutive_share']:>7.1%}")
    print(f"  유저당 서로 다른 타임스탬프 수 (중앙값)        "
          f"{stats['distinct_timestamps_per_user_median']:>7.0f}")
    print(f"  유저당 상호작용 수 (중앙값)                    "
          f"{stats['interactions_per_user_median']:>7.0f}")
    print(f"  그 둘의 비 (1에 가까울수록 순서가 살아 있음)   "
          f"{stats['distinct_over_interactions_median']:>7.2f}")
    print(f"  {args.burst_min}개 이상이 한 타임스탬프에 몰린 비율        "
          f"{stats['burst_share']:>7.1%}")
    print(f"\n  {verdict(stats)}")

    out = data_dir / "temporal_signal.json"
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\n  {out}에 저장했습니다.")


if __name__ == "__main__":
    main()
