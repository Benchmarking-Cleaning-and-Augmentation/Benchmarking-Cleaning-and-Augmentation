# Baby Products · 세션 G 확장 seed 2 (uniform_prune × SASRec)

원래 seed 1 결과([session_G](../session_G/README.md))를 대체하지 않는 추가 seed 실행입니다. 공용 러너의 `--seed`를 써서 `apply_methods.py --seed 2`(**편집 추출이 seed 2로 새로 이루어짐**)와 `run_experiments.py --shard G --seed 2`(모델 초기화·샘플링도 seed 2)를 실행했습니다. 데이터, 고정 코드(`method/coserec@9cf11dd` + 시퀀스 수정 `9a6af50`), config, 하이퍼파라미터, 평가 설정은 seed 1과 같습니다. jemalloc도 같은 설정입니다(`run_chain_G.sh`).

- 상태: `completed`(exit 0), 학습·top-50 추천 생성·평가 모두 성공, 약 8.6시간(12:43–21:20 UTC), CPU 4코어, GPU 없음
- 실행 커밋: `youngmin@f7de262`(체인 시작 시점), 편집 train SHA-256 `7c5bff9a15ff83c6…`(seed 2의 uniform_prune 편집, [weights.json](weights.json))
- 학습: 최적 epoch 9(valid NDCG@20 0.0260), 5회 연속 비개선으로 epoch 34에서 종료

| 검증 epoch | 4 | 9 | 14 | 19 | 24 | 29 | 34 |
|---|---:|---:|---:|---:|---:|---:|---:|
| valid NDCG@20 | 0.0230 | **0.0260** | 0.0255 | 0.0254 | 0.0252 | 0.0256 | 0.0258 |

## 테스트 지표 (seed 1과 나란히)

| K | 지표 | seed 1 | seed 2 |
|---:|---|---:|---:|
| 10 | Recall | 0.03766 | 0.03837 |
| 10 | NDCG | 0.02064 | 0.02074 |
| 20 | Recall | 0.05738 | 0.05871 |
| 20 | NDCG | 0.02559 | 0.02584 |
| 50 | Recall | 0.09971 | 0.10069 |
| 50 | NDCG | 0.03393 | 0.03411 |

seed 2: Coverage@20 0.3005, Gini@20 0.9842, ARP@20 822.4, Tail recall@20 0.00525. 전체 지표는 [metrics.csv](uniform_prune-5pct-SASRec-s2.metrics.csv)에 있고, `n_users_ranked`와 `n_users_with_truth`는 둘 다 150,777입니다.

## 시퀀스 수정이 필요했던 이유

uniform_prune는 seed마다 다른 사용자를 지워서, 학습 이력이 완전히 사라지는 사용자가 seed 1에서 4명, **seed 2에서 4명, seed 3에서 9명**입니다. 고정 코드의 `sequences.py`는 이런 사용자의 test 행을 만들지 못해 검증에서 멈추므로, session G의 수정본(`9a6af50`, [code-change](code-change/sequences.py.diff))을 이 머신의 고정 코드 사본에 적용한 채 실행했습니다. 이 수정으로 모든 사용자가 평가에 포함됩니다.

## 해석상 주의

- seed 1과 2의 차이는 편집 표본과 학습 무작위성이 함께 반영된 값입니다. 차이가 작아 보이지만(NDCG@20 0.0256 vs 0.0258) n=2~3이라 유의성은 주장하지 않습니다.
- Pure의 확장은 편집 train을 seed 1 것으로 고정하고 학습 seed만 바꿨습니다. 두 데이터셋의 seed 변동을 직접 같은 의미로 비교하지 마세요.

## 가중치 보관 상태: `not_uploaded`

체크포인트(`SASRec-Nov-19-2026_12-45-21.pth`)와 top-50 CSV는 이 컨테이너의 `runs/baby_products/runs/uniform_prune-5pct-SASRec-s2/` 안에만 있고 외부에 올리지 않았습니다. 컨테이너가 재부팅·회수될 수 있어서, 보관하려면 그 전에 옮겨야 합니다.
