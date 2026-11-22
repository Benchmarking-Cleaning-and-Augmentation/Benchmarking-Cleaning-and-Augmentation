# 확장 D · Baby Products repeat_add × BPR, seed 2

repeat_add × BPR(예산 5%)의 **seed 2** 한 run이 학습, 최적 체크포인트 복원, 사용자 150,777명의 top-50 추천 생성, K=10/20/50 평가까지 모두 성공했습니다(exit 0). 같은 방법의 LightGCN seed 2·3과 BPR seed 3은 다른 세션이 맡아 이 폴더에는 없습니다.

## 이 결과의 위치와 한계

- **고정된 seed 1 표와 별개인 확장입니다.** seed 1 결과(`session_D`)는 건드리지 않았고, 이 결과를 그 표에 합치지 않았습니다.
- **편집 seed와 모델 seed가 함께 바뀝니다.** `--seed 2`는 repeat_add의 복제 대상 추첨과 BPR의 초기화·negative sampling에 같이 쓰입니다. 그래서 두 요인을 분리할 수 없고, 아래 차이가 어느 쪽에서 왔는지는 이 실험으로 알 수 없습니다.
- **seed 하나(둘)로 유의성을 주장하지 않습니다.** 아래 차이는 같은 방법·같은 예산에서 seed만 바뀌었을 때의 변동 크기를 보여 주는 점 추정입니다.

## seed 1과 나란히 비교

| K | 지표 | seed 1 | seed 2 | 차이(seed 2−1) |
|---:|---|---:|---:|---:|
| 10 | Recall | 0.019320 | 0.019705 | +0.000385 |
| 10 | NDCG | 0.009458 | 0.009848 | +0.000390 |
| 10 | Gini | 0.996260 | 0.996198 | -0.000062 |
| 10 | Coverage | 0.187182 | 0.182878 | -0.004304 |
| 20 | Recall | 0.033069 | 0.032505 | -0.000564 |
| 20 | NDCG | 0.012900 | 0.013057 | +0.000157 |
| 20 | Gini | 0.994474 | 0.994360 | -0.000114 |
| 20 | Coverage | 0.279455 | 0.271569 | -0.007886 |
| 50 | Recall | 0.063160 | 0.061952 | -0.001207 |
| 50 | NDCG | 0.018829 | 0.018848 | +0.000019 |
| 50 | Gini | 0.990625 | 0.990259 | -0.000366 |
| 50 | Coverage | 0.446006 | 0.440202 | -0.005803 |

전체 지표(ARP, APLT, Tail recall 포함)는 [comparison-seed1-vs-seed2.csv](comparison-seed1-vs-seed2.csv), seed 2 원본은 [metrics.csv](metrics.csv)에 있습니다. 모두 테스트 성능이고, 반올림하지 않은 값입니다.

| 항목 | seed 1 (`session_D`) | seed 2 (이 확장) |
|---|---:|---:|
| 최적 epoch (0부터) | 14 | 14 |
| 최적 valid NDCG@20 | 0.0151 | 0.0157 |
| 학습한 epoch 수 | 40 | 40 |
| 학습 시간 | 약 40분 | 학습 876초(약 15분) + 검증 1,405초, 마지막 시작부터 평가까지 벽시계 약 39분 |
| 편집된 train 건수 | 986,505 (+46,976) | 986,505 (+46,976) |
| 편집된 train SHA-256 | `aea1fe570c671137…` | `fa06d95a8ddd62f6…` (전체: [edited-train-sha256.json](edited-train-sha256.json)) |
| 평가된 사용자 | 150,777 | 150,777 |

검증 NDCG@20 경과(5 epoch마다): epoch 4 / 9 / 14 / 19 / 24 / 29 / 34 / 39 = 0.0144 / 0.0152 / **0.0157** / 0.0156 / 0.0153 / 0.0150 / 0.0149 / 0.0146. epoch 14가 최고이고 개선 없는 검증이 5번 연속(epoch 19~39) 나와 epoch 39에서 멈췄습니다. 검증 점수는 4자리로 반올림된 값입니다.

## 조건

- **방법:** repeat_add는 train의 기존 상호작용을 복제해 예산 5% = 46,976건을 추가합니다. train이 939,529건에서 986,505건이 되며, 같은 (사용자, 상품) 쌍이 중복으로 들어갑니다(학습 로그의 "46976 duplicate (user, item) pairs" 안내 참고). 편집 소스는 `yunji` 커밋 `2749d9c4`([provenance](manifests/repeat_add-s2.provenance.json)).
- **데이터:** Amazon Reviews 2023 `Baby_Products`, 5-core leave-last-out. 사용자 150,777명, 상품 36,013개, train 939,529 / valid 150,777 / test 150,777건. 데이터 해시는 `session_D`의 [data-sha256.json](data-sha256.json)과 같습니다.
- **학습 설정:** seed 2, 최대 300 epochs, 검증 5 epoch마다, stopping_step 4, valid NDCG@20 기준 최적 모델. 설정은 동결된 config 그대로입니다([resolved-config.txt](resolved-config.txt)).
- **학습 코드:** `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`. BPR은 sequence 코드를 쓰지 않아 `sequences.py` 패치와 무관합니다.
- **실행 환경:** CPU 4코어, RAM 15GiB, GPU 없음. 패키지는 [environment.txt](environment.txt). 메모리 할당기는 기본 glibc malloc을 썼고 jemalloc은 쓰지 않았습니다(BPR은 CE 손실이 아니라 page fault 지연이 없습니다).
- **실행기:** `experiments/baby_products/run_extra_seeds_d.sh BPR`가 `run_experiments.py --shard D --seed 2 --backbones BPR --device cpu`를 돌렸습니다.

## 실행 이력

| 시도 | 시작 (UTC) | 결과 |
|---|---|---|
| 1 | 2026-11-21 08:26 | 약 5분 뒤 손으로 중단. 나머지 run을 다른 세션에 나눠 주려고 실행기를 BPR 전용으로 바꾸기 위해서였고 학습 실패가 아닙니다. 결과로 쓰지 않음 ([로그](logs/repeat_add-5pct-BPR-s2.attempt1-interrupted.log)) |
| 2 | 2026-11-21 08:31 | 완료, 09:10 종료 ([로그](logs/repeat_add-5pct-BPR-s2.log)) |

두 번째 시도 도중 실행기 스크립트(래퍼)를 종료해서 체인 로그에는 `COMPLETED` 줄이 없습니다. 완료 여부는 [training-status.json](training-status.json)(`state: completed`, `exit_code: 0`)과 결과 CSV·`topk.csv`의 존재로 확인했습니다.

## 파일과 가중치

- [manifests/](manifests/), [logs/](logs/), [training-status.json](training-status.json), [data-meta.json](data-meta.json), [weights.json](weights.json)
- **가중치와 top-50은 Git에 올리지 않았습니다.** 체크포인트(`BPR-Nov-21-2026_08-31-52.pth`, epoch 14 저장)와 `topk.csv`는 이 클라우드 머신에만 있고, 이름·크기·SHA-256과 상태(`not_uploaded`)만 [weights.json](weights.json)에 기록했습니다.
