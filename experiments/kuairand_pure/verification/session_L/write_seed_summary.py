"""Seed 1/2/3 comparison for Pure baseline x SASRec. Every number is read from the run files.

    python experiments/kuairand_pure/verification/session_L/write_seed_summary.py
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
R = ROOT / "experiments/kuairand_pure/results"
RUNS = {1: R / "session_L", 2: R / "extension_L_seed2", 3: R / "extension_L_seed3"}
OUT = R / "extension_L_summary"

man, met = {}, {}
for s, d in RUNS.items():
    man[s] = json.loads((d / f"baseline-SASRec-s{s}.manifest.json").read_text())
    met[s] = json.loads((d / f"baseline-SASRec-s{s}.metrics.json").read_text())
    assert man[s]["state"] == "completed" and man[s]["seed"] == s

rows = []  # (group, name, getter)
rows.append(("학습", "최적 epoch", lambda s: man[s]["best_epoch"]))
rows.append(("학습", "총 epoch", lambda s: man[s]["epochs_trained"]))
rows.append(("학습", "최고 검증 GAUC", lambda s: man[s]["best_valid_gauc"]))
for src, lab in [("standard_valid", "검증(일반)"), ("standard_test", "테스트(일반)"), ("random_test", "테스트(무작위)")]:
    for key, kl in [("pooled_auc", "pooled AUC"), ("user_weighted_auc", "GAUC"), ("macro_user_auc", "macro AUC")]:
        rows.append((f"노출 반응 예측 · {lab}", kl, lambda s, src=src, key=key: met[s][src][key]))
for src, lab in [("standard_test", "일반 테스트"), ("random_test", "무작위 테스트")]:
    for k in ("10", "20", "50"):
        for key in ("Recall", "NDCG"):
            rows.append((f"노출 후보 순위 · {lab}", f"{key}@{k}", lambda s, src=src, k=k, key=key: met[s][src]["exposed_candidate_ranking"]["at_k"][k][key]))
for k in ("10", "20", "50"):
    for key in ("ARP", "APLT", "Gini", "Coverage"):
        rows.append(("전체 vocabulary top-K", f"{key}@{k}", lambda s, k=k, key=key: met[s]["full_vocabulary"][k][key]))

table = []
for g, n, fn in rows:
    v = np.array([fn(s) for s in (1, 2, 3)], dtype=float)
    table.append({"group": g, "metric": n, "seed1": v[0], "seed2": v[1], "seed3": v[2], "mean": v.mean(), "std_ddof1": v.std(ddof=1), "min": v.min(), "max": v.max()})

with (OUT / "seed_comparison.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
(OUT / "seed_comparison.json").write_text(json.dumps({
    "n_seeds": 3, "std": "sample standard deviation, ddof=1",
    "seed_provenance": {"1": "locked pure-v1 run (results/session_L)", "2": "lock-external extension (results/extension_L_seed2)", "3": "lock-external extension (results/extension_L_seed3), resumed after epoch 108"},
    "rows": table}, indent=2, ensure_ascii=False) + "\n")

def fmt(m, v):
    return f"{v:.1f}" if m.startswith("ARP") else (f"{int(v)}" if m in ("최적 epoch", "총 epoch") else f"{v:.4f}")

md = []
last = None
for t in table:
    if t["group"] != last:
        md.append(f"\n### {t['group']}\n\n| 지표 | seed 1 | seed 2 | seed 3 | 평균 | 표준편차 |\n|---|---:|---:|---:|---:|---:|")
        last = t["group"]
    m = t["metric"]
    sd = t["std_ddof1"]
    sdt = (f"{sd:.1f}" if m.startswith("ARP") else (f"{sd:.1f}" if m in ("최적 epoch", "총 epoch") else f"{sd:.4f}"))
    md.append(f"| {m} | {fmt(m, t['seed1'])} | {fmt(m, t['seed2'])} | {fmt(m, t['seed3'])} | {fmt(m, t['mean'])} | {sdt} |")

(OUT / "README.md").write_text(f"""# Pure · baseline × SASRec · seed 1·2·3 비교 (세션 L)

세 run은 같은 코드·입력·설정이고 학습 seed만 다르다. **seed 1만 protocol-lock이 허용한 pure-v1의 잠긴 run**이고, seed 2·3은 lock 밖의 확장 실행이다(각각 [extension_L_seed2](../extension_L_seed2/README.md), [extension_L_seed3](../extension_L_seed3/README.md)). 18개 run 집계와 섞지 않는다.

- 평균은 3개 값의 산술평균, 표준편차는 표본 표준편차(ddof=1, n=3)다. n=3이라 표준편차 자체가 불안정하며, **유의성 검정이나 우열 주장은 하지 않는다.** 이 표는 seed 간 흔들림의 크기를 보여주는 용도다.
- 평가 집합(이벤트·사용자 수)은 세 seed 모두 같다. 모델 선택은 검증 GAUC(엄격한 개선, patience 5)다.
- seed 3은 컨테이너 재시작 뒤 epoch 108에서 이어 학습했다. 이어서 하기는 비트 단위로 같은 결과를 내도록 검증했다([resume_equivalence.json](../../verification/session_L/resume_equivalence.json), 9/9). seed 3은 부분집합 시험과 달리 끊기지 않은 기준 run이 없어서, 실제 재개가 같은 결과를 냈는지는 직접 비교하지 못했다.
- 세 run 모두 산출물을 독립적으로 재검증했다(`final_run_review.json`, 각 19/19).
{chr(10).join(md)}

전체 수치: [seed_comparison.csv](seed_comparison.csv), [seed_comparison.json](seed_comparison.json). 생성: `verification/session_L/write_seed_summary.py`.
""")
print("ok", len(table))
