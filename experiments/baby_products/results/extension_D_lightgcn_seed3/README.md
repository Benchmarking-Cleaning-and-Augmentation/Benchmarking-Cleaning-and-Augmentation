# 확장 D · Baby Products repeat_add × LightGCN, seed 3

repeat_add × LightGCN(예산 5%)의 **seed 3** 한 run이 학습, 최적 체크포인트 복원, 사용자 150,777명의 top-50 추천 생성, K=10/20/50 평가까지 모두 성공했습니다(exit 0). 실패 로그와 중단된 시도는 없습니다. seed 2와 repeat_add × BPR은 다른 세션 담당이라 이 세션에서 실행하지 않았습니다.

## 이 결과의 위치와 한계

- **고정된 seed 1 표와 별개인 확장입니다.** seed 1 결과(`session_D`)는 건드리지 않았고, 이 결과를 그 표에 합치지 않았습니다.
- **편집 seed와 모델 seed가 함께 바뀝니다.** `--seed 3`은 repeat_add의 복제 대상 추첨과 LightGCN의 초기화·negative sampling에 같이 쓰입니다. 그래서 두 요인을 분리할 수 없고, 아래 차이가 어느 쪽에서 왔는지는 이 실험으로 알 수 없습니다.
- **seed 몇 개로 유의성을 주장하지 않습니다.** seed 1과 seed 3은 점 추정 두 개일 뿐입니다. 같은 backbone·같은 예산에서 seed만 바뀌어도 지표가 이만큼 움직인다는 변동 크기를 보여 주는 용도입니다.

## seed 1과 나란히 비교 (테스트 지표)

| K | 지표 | seed 1 | seed 3 | 차이(seed 3−1) |
|---:|---|---:|---:|---:|
| 10 | Recall | 0.021595 | 0.021303 | -0.000292 |
| 10 | NDCG | 0.011400 | 0.011134 | -0.000266 |
| 10 | Gini | 0.982091 | 0.985535 | +0.003443 |
| 10 | Coverage | 0.304001 | 0.265599 | -0.038403 |
| 20 | Recall | 0.034302 | 0.034282 | -0.000020 |
| 20 | NDCG | 0.014591 | 0.014389 | -0.000203 |
| 20 | Gini | 0.974929 | 0.979396 | +0.004467 |
| 20 | Coverage | 0.423958 | 0.375170 | -0.048788 |
| 50 | Recall | 0.061488 | 0.061893 | +0.000405 |
| 50 | NDCG | 0.019941 | 0.019829 | -0.000111 |
| 50 | Gini | 0.960886 | 0.966904 | +0.006018 |
| 50 | Coverage | 0.606975 | 0.559409 | -0.047566 |

전체 지표(ARP, APLT, Tail recall 포함)는 [comparison-seed1-vs-seed3.csv](comparison-seed1-vs-seed3.csv), seed 3 원본은 [metrics.csv](metrics.csv)에 있습니다. 둘 다 테스트 성능이고, 반올림하지 않은 값입니다.

| 항목 | seed 1 (`session_D`) | seed 3 (이 확장) |
|---|---:|---:|
| 최적 epoch (0부터) | 54 | 49 |
| 최적 valid NDCG@20 | 0.0192 | 0.0193 |
| 학습한 epoch 수 | 80 (epoch 79에서 종료) | 75 (epoch 74에서 종료) |
| 학습 시간 | 약 29,157초(8시간 6분) + 검증 약 2,396초, 전체 소요 약 8시간 47분 | 학습 24,981초(6시간 56분) + 검증 2,018초, 전체 소요 약 7시간 32분 |
| 편집된 train 건수 / 추가 | 986,505 / 46,976 | 986,505 / 46,976 |
| 편집된 train SHA-256 | `aea1fe570c671137…` | `f56c772fe7bbace0…` (전체: [edited-train-sha256.json](edited-train-sha256.json)) |
| 평가된 사용자 | 150,777 | 150,777 |

검증 NDCG@20 경과(5 epoch마다, seed 3):

| epoch | 4 | 9 | 14 | 19 | 24 | 29 | 34 | 39 | 44 | 49 | 54 | 59 | 64 | 69 | 74 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| valid NDCG@20 | 0.0149 | 0.0154 | 0.0155 | 0.0158 | 0.0164 | 0.0176 | 0.0186 | 0.0189 | 0.0191 | **0.0193** | 0.0190 | 0.0189 | 0.0187 | 0.0185 | 0.0181 |

- epoch 49 이후 개선 없는 검증이 `stopping_step+1` = 5번 연속(epoch 54~74) 나와 epoch 74에서 멈췄고, epoch 49 체크포인트를 복원했습니다.
- seed 1은 epoch 54에서 0.0192가 최적이었고(epoch 49와 같은 값의 동점), seed 3은 epoch 49가 최적입니다. 지표 차이에는 이 체크포인트 시점 차이도 섞여 있습니다.
- 검증 점수는 4자리로 반올림된 값입니다.

## 데이터·학습 조건과 출처

- **데이터:** Amazon Reviews 2023 `Baby_Products`, 공식 5-core leave-last-out 분할입니다(사용자 150,777명, 상품 36,013개, train 939,529건 / valid 150,777건 / test 150,777건). [data-sha256.json](data-sha256.json)의 다섯 파일 해시가 `session_D/data-sha256.json`과 모두 같습니다(`meta.json` 포함).
- **repeat_add 편집(seed 3):** 예산(train의 5%) 46,976건을 모두 기존 (사용자, 상품) 쌍의 복제로 추가해 train이 986,505건이 됐습니다. 편집 소스는 `yunji` 커밋 `2749d9c4`이고, 편집된 train의 SHA-256 전체가 지정한 값 `f56c772fe7bbace0048e46ebec8dc8c3b6dba09c8b0568e05ecccdec972598e5`과 같음을 학습 시작 전에 확인했습니다.
- **학습 설정:** seed 3, 최대 300 epochs, eval_step=5, stopping_step=4, valid NDCG@20 기준 모델 선택, 전체 상품 대상 평가, 예산 5%. 인기도와 head/tail 구분은 편집 전 train 기준으로 고정했고 나머지 하이퍼파라미터는 동결된 config 그대로입니다. 설정을 줄이지 않았습니다. 명령은 [resolved-config.txt](resolved-config.txt)에 있습니다.
- **학습 코드:** `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 동결된 코드(수정 없음).
- **환경:** CPU 4코어(Intel Xeon 2.3GHz), 메모리 15GiB, GPU 없음(`--device cpu`), 한 번에 학습 1개. Python 3.12.3, PyTorch 2.15.0+cpu, RecBole 1.2.1. 패키지 목록은 [environment.txt](environment.txt)입니다. 이 머신에서는 다른 학습이 동시에 돌지 않았습니다.
- **실행:** `nohup setsid bash experiments/baby_products/run_extra_seeds_d.sh LightGCN 3`(2026-11-21 08:35 UTC 시작, 16:07 UTC 완료). 진행 로그는 [logs/](logs/)에 있습니다.

## 가중치

체크포인트(191MB)와 top-50 점수 파일(323MB)은 커밋하지 않았습니다. 이름·크기·SHA-256과 `not_uploaded` 상태만 [weights.json](weights.json)에 기록했습니다. 이 파일들은 이 클라우드 컨테이너 안에만 있고 외부로 업로드하지 않았습니다. 컨테이너는 비활성 상태가 길어지면 회수되며, 그때 이 파일들도 사라집니다.
