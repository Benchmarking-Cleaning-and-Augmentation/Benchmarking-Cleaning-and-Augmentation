# Session E 추가 seed · Baby Products uniform_prune (seed 2, 3)

`../session_E/`의 seed 1 결과에 이어, 같은 설정으로 seed 2·3을 더 돌린 결과입니다. 담당 uniform_prune BPR·LightGCN 네 run(seed 2·3 × 2백본)이 모두 학습, 최적 체크포인트 복원, 사용자 150,777명 top-50 추천 생성, K=10/20/50 평가까지 성공했습니다(exit 0). 가중치와 top-50 CSV는 올리지 않았습니다.

## 테스트 지표 @20 (seed 1은 `../session_E/metrics.csv`)

| 백본 | seed | 최적 epoch | valid NDCG@20 | Recall | NDCG | ARP | Gini | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BPR | 1 | 14 | 0.0152 | 0.03132 | 0.01228 | 1346.2 | 0.9950 | 0.2770 |
| BPR | 2 | 9 | 0.0150 | 0.03138 | 0.01228 | 1431.0 | 0.9973 | 0.1859 |
| BPR | 3 | 19 | 0.0153 | 0.03154 | 0.01277 | 1236.0 | 0.9910 | 0.3713 |
| LightGCN | 1 | 54 | 0.0189 | 0.03313 | 0.01367 | 713.6 | 0.9767 | 0.4104 |
| LightGCN | 2 | 54 | 0.0186 | 0.03298 | 0.01389 | 743.4 | 0.9781 | 0.4079 |
| LightGCN | 3 | 54 | 0.0187 | 0.03312 | 0.01409 | 742.8 | 0.9772 | 0.4082 |

- 전체 지표(반올림 없음)는 [metrics.csv](metrics.csv)에 있습니다(seed 2·3만).
- 정확도(Recall·NDCG)는 seed 사이 차이가 작고, BPR의 Coverage·ARP·Gini는 seed에 따라 움직임이 큽니다.
- seed가 바뀌면 uniform_prune이 고르는 삭제 샘플과 모델 초기화·negative sampling이 함께 바뀝니다. 그래서 변동의 원인을 하나로 가를 수 없고, 유의성 검정은 하지 않았습니다.

## 조건

- 데이터·예산·학습 설정·코드는 seed 1과 같습니다. `uniform_prune-s{seed}` 편집은 `--seed`로 만들었고(예산 46,976건 제거, train 892,553건), 편집 provenance는 [manifests/](manifests/)에 있습니다.
- 실행: `python experiments/baby_products/run_experiments.py --shard E --seed {2,3} --device cpu` (CPU 4코어). 진행 로그는 [logs/](logs/), 상태는 [training-status.json](training-status.json)에 있습니다.
- 두 seed 모두 `n_users_ranked`·`n_users_with_truth`가 150,777입니다.
- seed 1이 아닌 run은 이름에 `-s{seed}`가 붙고 `training-status.json`을 seed 1 파일과 공유합니다.
