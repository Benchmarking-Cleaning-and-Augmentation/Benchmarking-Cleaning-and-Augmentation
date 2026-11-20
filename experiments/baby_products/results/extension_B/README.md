# Baby Products · random_drop 추가 학습 seed 2, 3 (BPR, LightGCN)

seed 1 결과는 [../session_B/](../session_B/README.md)에 그대로 있고 이 폴더는 건드리지 않았습니다. 여기에는 학습 seed 2, 3의 네 run(BPR·LightGCN × 2)을 추가했습니다. 네 run 모두 학습, 최적 체크포인트 복원, 사용자 150,777명 top-50 추천 생성, K=10/20/50 평가를 끝까지 마쳤고 종료 코드는 0입니다.

## 무엇을 바꿨나

- **모델 학습 seed만 2, 3으로 바꿨습니다. random_drop 편집은 seed 1의 것을 그대로 썼습니다**(46,976건 제거, train 892,553건, SHA-256 `4851e5d9…`). 그래서 아래의 seed 사이 차이는 같은 편집 데이터 위에서의 모델 초기화·negative sampling·배치 순서 같은 **학습 무작위성만** 반영합니다.
- 편집도 seed마다 새로 뽑은 다른 세션의 추가 seed(예: `../session_C_extra_seeds/`)와는 설계가 다릅니다. 그쪽 표준편차에는 편집 무작위성이 섞여 있어 두 값을 직접 비교하면 안 됩니다.
- 매니페스트에 실제 학습 seed(`training_seed` 2 또는 3)와 `edit_seed` 1을 따로 기록했고, 지표 CSV의 seed 열도 2 또는 3입니다. 편집 train 해시는 session B 기록과 같습니다.
- 데이터 4개 파일(`train`, `valid`, `test`, `item_stats`)의 SHA-256도 session B 기록과 일치함을 실행 전에 확인했습니다. 재분할이나 새 편집을 만들지 않았습니다.
- 학습·평가 코드와 설정은 seed 1과 같습니다(`method/coserec` 커밋 `9cf11dda…`의 동결 사본, 최대 300 epochs, eval_step=5, stopping_step=4, valid NDCG@20 기준 최적 체크포인트 복원, top-50 추천, K=10/20/50 평가).
- 실행기는 [`kuairand_pure/extension_B/run_baby_seed.py`](../../../kuairand_pure/extension_B/run_baby_seed.py)를 수정 없이 썼고, 순차·재개 체인은 [`extra_seeds/run_chain_B.sh`](../../extra_seeds/run_chain_B.sh)입니다.

## 테스트 지표 @20 (seed 1은 `../session_B/metrics.csv`)

| 백본 | seed | 최적 epoch (valid NDCG@20) | 학습 epoch 수 | Recall | NDCG | Coverage |
|---|---:|---|---:|---:|---:|---:|
| BPR | 1 | 9 (0.0154) | 35 | 0.03150 | 0.01251 | 0.190 |
| BPR | 2 | 14 (0.0155) | 40 | 0.03182 | 0.01276 | 0.261 |
| BPR | 3 | 19 (0.0149) | 45 | 0.03140 | 0.01245 | 0.384 |
| BPR | 평균 ± 표준편차 | | | 0.03157 ± 0.00022 | 0.01258 ± 0.00016 | 0.278 ± 0.098 |
| LightGCN | 1 | 49 (0.0190) | 75 | 0.03445 | 0.01436 | 0.363 |
| LightGCN | 2 | 49 (0.0185) | 75 | 0.03339 | 0.01384 | 0.368 |
| LightGCN | 3 | 49 (0.0187) | 75 | 0.03307 | 0.01397 | 0.361 |
| LightGCN | 평균 ± 표준편차 | | | 0.03364 ± 0.00073 | 0.01406 ± 0.00027 | 0.364 ± 0.004 |

표준편차는 표본 표준편차(n−1)입니다. K=10/20/50의 전체 지표와 ARP·APLT·Gini·tail recall의 세 seed 값, 평균, 표준편차는 [summary_seeds.csv](summary_seeds.csv)에 있고, seed 2, 3의 전체 지표 행은 각 `*.metrics.csv`에 있습니다. 테스트 지표와 모델 선택에 쓴 검증 지표는 구분합니다.

## 읽을 때 주의

- **정확도(Recall, NDCG)는 seed 사이 차이가 작습니다.** BPR의 NDCG@20은 0.0125~0.0128, LightGCN은 0.0138~0.0144입니다.
- **BPR의 인기 집중도는 seed에 크게 흔들립니다.** Coverage@20이 0.190, 0.261, 0.384이고 ARP@20은 1,417에서 1,230으로 내려옵니다. 최적 epoch도 9, 14, 19로 다릅니다. 이 지표들로 기법 간 작은 차이를 읽을 때는 이 정도 흔들림을 기준으로 삼아야 하고, 이 값만으로 정확도 변화를 말하지는 않습니다.
- **LightGCN은 세 seed가 매우 안정적입니다.** 최적 epoch가 모두 49이고 Coverage@20이 0.361~0.368입니다. 이 폴더의 편집이 같아서 LightGCN의 변동은 학습 무작위성만으로 이 정도입니다.
- seed가 3개라서 표준편차는 대략적인 잡음 크기일 뿐 신뢰구간이 아니고, 유의성 검정은 하지 않았습니다. 최적 epoch는 5 epoch마다 하는 검증 중에서 고르므로, 평가 간격이 이 값의 해상도입니다.
- 이 결과 자체로는 random_drop의 효과를 말해 주지 않습니다. baseline과의 비교는 같은 seed, 같은 백본끼리 공통 감사에서 합니다.

## 환경과 실행 기록

- 환경은 session B의 seed 1과 같은 패키지 버전(PyTorch 2.15.0+cpu, RecBole 1.2.1, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1)이고, 메모리 할당기 설정은 쓰지 않았습니다. CPU 4코어, RAM 15GB, GPU 없음입니다.
- 순서와 시각(UTC, 2026-11-19~20): BPR s2 22:03–22:38, LightGCN s2 00:36–07:37, BPR s3 07:37–08:17, LightGCN s3 08:17–16:43. 한 번에 하나씩만 학습했습니다.
- **LightGCN seed 2는 컨테이너 재시작으로 한 번 끊겼습니다.** 첫 시도는 11-19 22:39에 시작해 11-20 00:33경 epoch 18에서 중단됐고, 이어달리기를 지원하지 않아 00:36에 처음부터 다시 학습해 07:37에 끝냈습니다. 끊긴 시도의 로그는 `random_drop-5pct-LightGCN-s2.attempt1-container-restarted.recbole-train.log.txt`로 보존했고 결과가 아닙니다. 두 시도의 epoch 14 검증 점수가 0.0154로 같아서 같은 학습이 재현되었습니다. 평가한 모델은 두 번째 시도입니다.
- 실행기의 표준 출력 로그(`*.log.txt`)에는 시작 부분만 있어서 전체 학습·검증 경과는 RecBole의 로그를 `*.recbole-train.log.txt`로 함께 보관했습니다. 상태는 `status-s2.json`, `status-s3.json`에 있습니다.

## 가중치·top-50

가중치(`.pth`)와 top-50 추천 CSV는 이 컨테이너의 `runs/baby_products/extension_B/`에만 있고 Git에 올리지 않았으며 업로드하지 않았습니다(`not_uploaded`). 컨테이너가 정리되면 사라지므로 보관이 필요하면 별도로 올려야 합니다. 신뢰할 수 있는 출처의 체크포인트만 로드하세요.
