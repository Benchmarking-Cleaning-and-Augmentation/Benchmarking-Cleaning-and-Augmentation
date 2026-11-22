# 확장 D · Baby Products repeat_add × LightGCN, seed 2

repeat_add × LightGCN(예산 5%)의 **seed 2** 한 run이 학습, 최적 체크포인트 복원, 사용자 150,777명의 top-50 추천 생성, K=10/20/50 평가까지 모두 성공했습니다(exit 0). 실패한 시도는 없고 중단 없이 한 번에 끝났습니다. seed 3과 repeat_add × BPR은 이 세션의 담당이 아니라서 실행하지 않았습니다.

## 이 결과의 위치와 한계

- **고정된 seed 1 표와 별개인 확장입니다.** seed 1 결과(`session_D`)는 건드리지 않았고, 이 결과를 그 표에 합치지 않았습니다.
- **편집 seed와 모델 seed가 함께 바뀝니다.** `--seed 2`는 repeat_add가 복제할 이벤트의 추첨과 LightGCN의 초기화·negative sampling에 같이 쓰입니다. 그래서 두 요인을 분리할 수 없고, 아래 차이가 어느 쪽에서 왔는지 말할 수 없습니다.
- **seed 몇 개로 유의성을 주장하지 않습니다.** seed 1과 2는 점 추정 2개일 뿐이고, 같은 backbone·예산에서 seed만 바뀌어도 지표가 이만큼 움직인다는 변동 크기를 보여 주는 용도입니다.
- repeat_add는 기존 이벤트를 복제하는 것이라, 편집된 train 986,505건의 서로 다른 (사용자, 상품) 쌍은 원래 train과 같은 939,529개입니다. 새 쌍이 추가된 것이 아니라 기존 상호작용의 가중치가 커진 것입니다.

## seed 1과 나란히 비교

| K | 지표 | seed 1 (`session_D`) | seed 2 | 차이(seed 2−1) |
|---:|---|---:|---:|---:|
| 10 | Recall | 0.021595 | 0.021721 | +0.000126 |
| 10 | NDCG | 0.011400 | 0.011442 | +0.000042 |
| 10 | Gini | 0.982091 | 0.986604 | +0.004513 |
| 10 | Coverage | 0.304001 | 0.256713 | -0.047288 |
| 20 | Recall | 0.034302 | 0.034780 | +0.000478 |
| 20 | NDCG | 0.014591 | 0.014718 | +0.000126 |
| 20 | Gini | 0.974929 | 0.980652 | +0.005722 |
| 20 | Coverage | 0.423958 | 0.366340 | -0.057618 |
| 50 | Recall | 0.061488 | 0.063173 | +0.001685 |
| 50 | NDCG | 0.019941 | 0.020297 | +0.000356 |
| 50 | Gini | 0.960886 | 0.968592 | +0.007706 |
| 50 | Coverage | 0.606975 | 0.547219 | -0.059756 |

전체 지표(ARP, APLT, Tail recall 포함)는 [comparison-seed1-vs-seed2.csv](comparison-seed1-vs-seed2.csv), seed 2 원본은 [metrics.csv](metrics.csv)에 있습니다. 둘 다 테스트 성능이고, 반올림하지 않은 값입니다.

| 항목 | seed 1 (`session_D`) | seed 2 (이 확장) |
|---|---:|---:|
| 최적 epoch (0부터) | 54 | 49 |
| 최적 valid NDCG@20 | 0.0192 | 0.0194 |
| 학습한 epoch 수 | 80 | 75 (epoch 74에서 종료) |
| 학습 시간 | 약 8시간 47분(전체 소요) | 학습 31718초(8시간 49분) + 검증 2282초(38분), 시작부터 평가 완료까지 벽시계 9시간 28분 |
| 편집된 train 건수 / 추가 | 986,505 / 46,976 | 986,505 / 46,976 |
| 편집된 train SHA-256 | `aea1fe570c6711376438c1a3652df53b2298ad705dca8874edff4c13c4e2e04b` | `fa06d95a8ddd62f6…` (전체: [edited-train-sha256.json](edited-train-sha256.json)) |
| 평가된 사용자 | 150,777 | 150,777 |

검증 NDCG@20 경과(5 epoch마다):

| epoch | 4 | 9 | 14 | 19 | 24 | 29 | 34 | 39 | 44 | 49 | 54 | 59 | 64 | 69 | 74 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| valid NDCG@20 | 0.0146 | 0.0153 | 0.0156 | 0.0161 | 0.0164 | 0.0175 | 0.0185 | 0.0191 | 0.0193 | **0.0194** | 0.0192 | 0.0188 | 0.0187 | 0.0185 | 0.0181 |

- 최적 epoch 49의 0.0194를 epoch 54, 59, 64, 69, 74의 검증 5번이 모두 넘지 못해(0.0192, 0.0188, 0.0187, 0.0185, 0.0181) 조기 종료됐습니다. `stopping_step=4`는 RecBole에서 비개선 5번째에 멈추는 설정입니다.
- 검증 점수는 4자리로 반올림된 값입니다.
- seed 1은 epoch 54, seed 2는 epoch 49가 최적입니다. 지표 차이에는 이 체크포인트 시점 차이도 섞여 있으므로 해석에 주의가 필요합니다.

## 조건

- **데이터:** Amazon Reviews 2023 `Baby_Products`, 공식 5-core leave-last-out 분할. 사용자 150,777명, 상품 36,013개, train 939,529 / valid 150,777 / test 150,777건. 학습 전에 이 머신에서 다시 계산한 해시가 `session_D`의 [data-sha256.json](../session_D/data-sha256.json)과 일치했고(`meta.json`은 경로만 달라 해시가 다름), [data-sha256.json](data-sha256.json)에 이 머신의 값을 적었습니다.
- **repeat_add:** 예산 5% = 46,976건을 모두 추가, 편집 소스는 `yunji` 커밋 `2749d9c4`([provenance](manifests/repeat_add-s2.provenance.json)). 학습 시작 전에 편집된 train의 SHA-256이 지시받은 값(`fa06d95a…`)과 같은지, 행 수가 986,505건인지 확인했습니다.
- **학습 설정:** seed 2, 최대 300 epochs, 검증 5 epoch마다, stopping_step 4, valid NDCG@20 기준 최적 모델, 전체 상품 대상 평가. LightGCN 임베딩 64, 학습률 0.001. 나머지는 동결된 config 그대로입니다. 전체 설정은 [resolved-config.txt](resolved-config.txt)에 있습니다.
- **학습 코드:** `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 동결된 코드(수정 없음). LightGCN은 `sequences.py`를 쓰지 않아 이 패치와 무관하고, repeat_add는 이력을 지우지 않아 빈 이력 사용자도 없습니다.
- **실행 환경:** CPU 4코어, RAM 15GiB, GPU 없음(`--device cpu`). 패키지는 [environment.txt](environment.txt)(PyTorch 2.15.0 CUDA 빌드를 CPU로 실행, RecBole 1.2.1). jemalloc 등 메모리 할당기 설정은 쓰지 않았습니다.
- **경고:** pandas 3의 Copy-on-Write 경고가 로그에 나올 수 있지만 결측 셀이 0개라서 결과에는 영향이 없습니다.
- **실행기:** [`experiments/baby_products/run_extra_seeds_d.sh`](../../run_extra_seeds_d.sh) `LightGCN 2`가 `run_experiments.py --shard D --seed 2 --backbones LightGCN --device cpu`를 실행했습니다. 편집은 학습 전에 `apply_methods.py --seed 2 --methods repeat_add`로 먼저 만들어 해시를 확인한 뒤 시작했습니다.

## 파일과 가중치

- [manifests/](manifests/), [logs/](logs/)(실행기 로그, RecBole의 전체 학습 로그, 큐·체인·편집 로그), [training-status.json](training-status.json), [training-summary.json](training-summary.json), [data-meta.json](data-meta.json), [weights.json](weights.json)
- RecBole의 전체 학습 로그는 [logs/repeat_add-5pct-LightGCN-s2.recbole-train.log](logs/repeat_add-5pct-LightGCN-s2.recbole-train.log)입니다. 실행기 로그에는 시작 부분만 있습니다.
- **가중치와 top-50은 Git에 올리지 않았습니다.** 체크포인트(`LightGCN-Nov-21-2026_08-36-27.pth`, 191,284,947 bytes, epoch 49 저장)와 `topk.csv`(323MB)는 이 클라우드 머신에만 있고, 이름·크기·SHA-256과 상태(`not_uploaded`)를 [weights.json](weights.json)에 적었습니다. 컨테이너가 정리되면 사라지므로 보관이 필요하면 따로 올려야 합니다.
