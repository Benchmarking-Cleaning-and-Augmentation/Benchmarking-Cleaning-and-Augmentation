# 확장 D · Baby Products repeat_add × BPR, seed 3

repeat_add × BPR(예산 5%)의 **seed 3** 한 run이 학습, 최적 체크포인트 복원, 사용자 150,777명의 top-50 추천 생성, K=10/20/50 평가까지 모두 성공했습니다(exit 0, `n_users_ranked` = `n_users_with_truth` = 150,777). 실패한 시도와 중단은 없었습니다. seed 2와 repeat_add × LightGCN은 다른 세션 담당이라 실행하지 않았습니다.

## 이 결과의 위치와 한계

- **고정된 seed 1 표와 별개인 확장입니다.** seed 1 결과(`session_D`)는 건드리지 않았고, 이 결과를 그 표에 합치지 않았습니다.
- **편집 seed와 모델 seed가 함께 바뀝니다.** `--seed 3`은 repeat_add의 복제 대상 추첨(`apply_methods.py --seed 3 --methods repeat_add`)과 BPR의 초기화·음성 샘플링(`run_backbone.py --seed 3`)에 같이 쓰입니다. 그래서 두 요인을 분리할 수 없고, 아래 차이가 어느 쪽에서 왔는지는 이 실험으로 알 수 없습니다.
- **seed가 2개(1, 3)뿐이라 유의성을 주장하지 않습니다.** 같은 backbone·예산에서 seed만 바뀌어도 지표가 이만큼 움직인다는 변동 크기를 보여 주는 점 추정 한 쌍일 뿐입니다.
- repeat_add는 이미 있는 (사용자, 아이템) 쌍을 복제하므로(`n_duplicate_pairs_in_train` = 46,976) 고유 쌍은 939,529로 그대로이고 train 행만 986,505로 늘어납니다.

## seed 1과 나란히 비교

| K | 지표 | seed 1 (`session_D`) | seed 3 (이 확장) | 차이(seed 3−1) |
|---:|---|---:|---:|---:|
| 10 | Recall | 0.019320 | 0.019333 | +0.000013 |
| 10 | NDCG | 0.009458 | 0.009552 | +0.000093 |
| 10 | Gini | 0.996260 | 0.995978 | -0.000282 |
| 10 | Coverage | 0.187182 | 0.190764 | +0.003582 |
| 20 | Recall | 0.033069 | 0.032432 | -0.000637 |
| 20 | NDCG | 0.012900 | 0.012835 | -0.000065 |
| 20 | Gini | 0.994474 | 0.994002 | -0.000472 |
| 20 | Coverage | 0.279455 | 0.284231 | +0.004776 |
| 50 | Recall | 0.063160 | 0.061329 | -0.001831 |
| 50 | NDCG | 0.018829 | 0.018527 | -0.000302 |
| 50 | Gini | 0.990625 | 0.989716 | -0.000909 |
| 50 | Coverage | 0.446006 | 0.455863 | +0.009858 |

전체 지표(ARP, APLT, Tail recall 포함)는 [comparison-seed1-vs-seed3.csv](comparison-seed1-vs-seed3.csv), seed 3 원본은 [metrics.csv](metrics.csv)에 있습니다. 둘 다 테스트 성능이고, 반올림하지 않은 값입니다.

| 항목 | seed 1 (`session_D`) | seed 3 (이 확장) |
|---|---:|---:|
| 최적 epoch (0부터) | 14 | 14 |
| 최적 valid NDCG@20 | 0.0151 | 0.0154 |
| 학습한 epoch 수 | 40 (epoch 39에서 종료) | 40 (epoch 39에서 종료) |
| 첫 epoch train loss | 331.8272 | 331.7671 |
| 전체 소요(로딩·학습·검증·추천·평가) | 약 40분 24초 | 약 35분 08초 (2026-11-21 08:42:01–09:17:09 UTC) |
| 편집된 train 건수 | 986,505 (편집 46,976건) | 986,505 (편집 46,976건) |
| 편집된 train SHA-256 | `aea1fe570c6711376438c1a3652df53b2298ad705dca8874edff4c13c4e2e04b` | `f56c772fe7bbace0048e46ebec8dc8c3b6dba09c8b0568e05ecccdec972598e5` |
| 평가된 사용자 | 150,777 | 150,777 |

검증 NDCG@20 경과(5 epoch마다, epoch 4~39):

| epoch | 4 | 9 | 14 | 19 | 24 | 29 | 34 | 39 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| seed 1 | 0.0140 | 0.0151 | 0.0151 | 0.0147 | 0.0148 | 0.0145 | 0.0144 | 0.0140 |
| seed 3 | 0.0144 | 0.0152 | **0.0154** | 0.0153 | 0.0146 | 0.0147 | 0.0141 | 0.0140 |

- 두 seed 모두 epoch 14가 최적이고, 그 뒤 개선 없는 검증이 5번 연속(epoch 19~39) 나와 epoch 39에서 멈췄습니다. seed 1의 0.0151은 epoch 9·14가 같은 값이며 RecBole은 동점도 개선으로 세므로 마지막 동점인 epoch 14가 최적으로 잡혔습니다.
- 검증 점수는 4자리로 반올림된 값입니다.
- 첫 epoch train loss는 seed 1과 다릅니다(331.8272 vs 331.7671).

## 실행 기록

- 하드웨어: Intel Xeon vCPU 4개 @ 2.10GHz, RAM 15 GiB, GPU 없음(`--device cpu`), Python 3.12.3, torch 2.15.0+cpu(PyPI), RecBole 1.2.1. 패키지 목록은 [environment.txt](environment.txt).
- 시작 전에 같은 머신에서 도는 다른 학습이 없음을 확인했고, 큐는 하나만 돌렸습니다(`flock`).
- 실행: `nohup setsid bash experiments/baby_products/run_extra_seeds_d.sh BPR 3`([run_extra_seeds_d.sh](run_extra_seeds_d.sh)). 내부적으로 `run_experiments.py --shard D --seed 3 --backbones BPR --device cpu`를 돌렸고 dry-run은 정확히 1개(repeat_add BPR)였습니다.
- 실행 시 저장소 HEAD: `0f3f141b84ba824b9e96f47802da6901790ed058`. 학습 코드는 `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 동결된 코드이고, 편집 소스는 `yunji` 커밋 `2749d9c4`([provenance](manifests/repeat_add-s3.provenance.json))입니다.
- 설정은 seed 1과 같습니다(최대 300 epochs, 검증 5 epoch마다, stopping_step 4, valid NDCG@20 기준 최적 모델, 예산 5%, CPU, 한 번에 학습 1개). 전체 설정은 [resolved-config.txt](resolved-config.txt).
- 데이터(Amazon Reviews 2023 `Baby_Products`, 5-core leave-last-out: 사용자 150,777 / 아이템 36,013 / train 939,529 / valid·test 각 150,777)의 해시는 이 머신에서 다시 계산해 `session_D`의 [data-sha256.json](../session_D/data-sha256.json)과 모두 같음을 확인했습니다(`meta.json` 포함). 해시는 [data-sha256.json](data-sha256.json)에 있습니다.
- 컨테이너 재시작에 따른 중단은 없었습니다.
- 파일: [manifests/](manifests/), [logs/](logs/), [training-status.json](training-status.json), [data-meta.json](data-meta.json), [edited-train-sha256.json](edited-train-sha256.json).

## 가중치와 top-50

- **가중치와 top-50은 Git에 올리지 않았습니다.** 체크포인트(`BPR-Nov-21-2026_08-42-44.pth`, 143,465,659 bytes, epoch 14 저장)와 `topk.csv`(322,819,178 bytes)는 이 클라우드 머신의 `runs/baby_products/runs/repeat_add-5pct-BPR-s3/`에만 있습니다. 이름·크기·SHA-256과 상태(`not_uploaded`)만 [weights.json](weights.json)에 기록했습니다.
- 컨테이너가 정리되면 이 파일들도 사라집니다. 보관이 필요하면 그 전에 옮겨야 합니다.
