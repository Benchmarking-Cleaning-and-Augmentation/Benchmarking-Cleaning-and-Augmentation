# Session C 추가 seed · Baby Products random_add × BPR, LightGCN (seed 2, 3)

seed 1 결과는 [../session_C/](../session_C/README.md)에 그대로 있고 이 폴더는 건드리지 않았습니다. 여기에는 seed 2, 3 네 run(BPR·LightGCN × 2)을 추가했습니다. 네 run 모두 학습 → 최적 체크포인트 복원 → 사용자 150,777명 top-50 생성 → K=10/20/50 평가를 끝까지 마쳤고 종료 코드는 0입니다.

## seed가 바꾸는 것
- **편집 seed와 백본 seed가 함께 바뀝니다.** `intervene.py --seed S`로 random_add 편집 46,976건(5%)을 새로 뽑고, 같은 S로 `run_backbone.py --seed S`를 학습합니다. 편집 train 해시는 seed마다 다릅니다([edited-train-sha256.json](edited-train-sha256.json)). 그래서 아래 표준편차에는 편집 무작위성과 학습 무작위성이 섞여 있습니다.
- 데이터, 동결 코드·config, 예산(5%), 학습 조건(최대 300 epochs, eval_step=5, stopping_step=4, valid NDCG@20 기준 선택)은 seed 1과 같습니다. 데이터는 공식 5-core leave-last-out입니다.
- KuaiRand-Pure 확장 실험(`experiments/kuairand_pure/results/extension_C/`)은 편집을 seed 1로 고정하고 학습 seed만 바꿨습니다. 두 표준편차를 직접 비교하면 안 됩니다.
- 실행기는 [`run_extra_seeds.py`](../../run_extra_seeds.py)입니다(seed 1은 거부). seed 1을 만든 `run_experiments.py`는 수정하지 않았습니다.

## 테스트 지표 (`summary_seeds.csv`, 전체 지표는 `metrics.csv`)

| 백본 | seed | 최적 epoch (valid NDCG@20) | 조기 종료 | Recall@20 | NDCG@20 | NDCG@50 | Coverage@20 |
|---|---|---|---|---:|---:|---:|---:|
| BPR | 1 | 9 (0.0152) | epoch 34 | 0.0323 | 0.0128 | 0.0187 | 0.216 |
| BPR | 2 | 14 (0.0154) | epoch 40 | 0.0319 | 0.0127 | 0.0186 | 0.309 |
| BPR | 3 | 14 (0.0150) | epoch 40 | 0.0322 | 0.0125 | 0.0182 | 0.310 |
| BPR | 평균 ± 표준편차 | | | 0.0322 ± 0.0002 | 0.0127 ± 0.0001 | 0.0185 ± 0.0002 | 0.278 ± 0.054 |
| LightGCN | 1 | 44 (0.0183) | epoch 69 | 0.0341 | 0.0144 | 0.0199 | 0.409 |
| LightGCN | 2 | 49 (0.0183) | epoch 75 | 0.0328 | 0.0137 | 0.0191 | 0.461 |
| LightGCN | 3 | 49 (0.0181) | epoch 75 | 0.0331 | 0.0138 | 0.0190 | 0.461 |
| LightGCN | 평균 ± 표준편차 | | | 0.0334 ± 0.0007 | 0.0140 ± 0.0004 | 0.0193 ± 0.0005 | 0.444 ± 0.031 |

표준편차는 표본 표준편차(n−1)입니다. seed 1은 `../session_C/metrics.csv`의 값이며, 이 폴더의 `metrics.csv`에도 비교하기 쉽게 같은 행을 복사해 두었습니다.

## 읽을 때 주의
- seed가 3개라서 표준편차는 대략적인 잡음 크기이지 신뢰구간이 아닙니다.
- Coverage@20은 seed 사이 차이가 상대적으로 큽니다(BPR 0.216 → 0.31). seed 1 BPR은 최적 epoch가 9로 일찍 잡혔고 seed 2, 3은 14입니다. seed 1의 낮은 coverage와 같이 보면 좋습니다.
- LightGCN seed 2, 3의 Coverage@20이 소수점 끝자리까지 같습니다. 두 run이 다른 값을 낸 것이 맞고(편집 해시가 다르고, top-20 추천 칸 중 같은 칸은 약 1.5%), 추천된 서로 다른 상품 수가 둘 다 16,619개로 우연히 같은 것입니다.
- 모델 선택과 평가는 seed 1과 같고 test로 튜닝하지 않았습니다.

## 실행 기록·재시작
- 실행: 2026-11-18, CPU(Intel Xeon vCPU 4개, 스레드 4, GPU 없음). BPR s2 09:45–10:18 UTC, LightGCN s2 10:18–18:25 UTC, BPR s3 18:25–19:00 UTC.
- **LightGCN seed 3은 컨테이너 재시작으로 한 번 끊겼습니다.** 19:00 UTC에 시작해 epoch 46에서 중단됐고, 이어달리기를 지원하지 않아 11-18 23:58 UTC에 처음부터 다시 학습해 11-19 07:21 UTC에 끝냈습니다. 로그가 이어붙여 쓰는 방식이라 `logs/random_add-5pct-LightGCN-s3.log`에는 두 시도가 모두 들어 있습니다. 평가한 모델은 두 번째 시도(`LightGCN-Nov-18-2026_23-58-38.pth`)이며, 두 시도의 epoch 45 train loss가 16.1008로 같아 같은 학습이 재현되었습니다.
- 학습 프로세스와 평가 프로세스의 종료 코드는 [training-status.json](training-status.json)에 있습니다.

## 가중치·top-50
- **가중치는 Git에 올리지 않았습니다.** 체크포인트 해시와 로컬 경로만 [weights.json](weights.json)에 있고 모두 `external_upload_status: not_uploaded`입니다.
- seed 2, 3의 top-50 목록은 seed 1과 달리 압축본도 만들지 않았습니다. 필요하면 로컬 `runs/baby_products/runs/<run>/topk.csv`를 쓰고, 컨테이너가 정리되면 사라지므로 보관이 필요하면 알려 주세요.
