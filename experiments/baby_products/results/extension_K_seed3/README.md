# 확장 K · Baby Products random_drop × SASRec, seed 3

random_drop × SASRec(예산 5%)의 **seed 3** 한 run이 학습, 최적 체크포인트 복원, 사용자 150,777명의 top-50 추천 생성, K=10/20/50 평가까지 모두 성공했습니다(exit 0). 한 번에 끝까지 돌았고 중단된 시도는 없습니다. seed 2는 [`../extension_K_seed2/`](../extension_K_seed2/README.md)에 있습니다.

## 이 결과의 위치와 한계

- **고정된 seed 1 표와 별개인 확장입니다.** seed 1 결과(`session_K`)는 건드리지 않았고, 이 결과를 그 표에 합치지 않았습니다.
- **편집 seed와 모델 seed가 함께 바뀝니다.** `--seed 3`은 random_drop의 삭제 대상 추첨과 SASRec의 초기화·배치 추출에 같이 쓰입니다. 그래서 두 요인을 분리할 수 없고, seed 사이의 차이가 어느 쪽에서 왔는지는 이 실험으로 알 수 없습니다.
- **seed 3개로 유의성을 주장하지 않습니다.** 아래 숫자는 점 추정 3개일 뿐이고, 같은 backbone·같은 예산에서 seed만 바뀌어도 지표가 이만큼 움직인다는 변동 크기를 보여 주는 용도입니다.

## seed 1·2와 나란히 비교

| K | 지표 | seed 1 | seed 2 | seed 3 |
|---:|---|---:|---:|---:|
| 10 | Recall | 0.037181 | 0.039986 | 0.038819 |
| 10 | NDCG | 0.020319 | 0.022205 | 0.021513 |
| 10 | Gini | 0.986770 | 0.940108 | 0.925729 |
| 10 | Coverage | 0.244467 | 0.724461 | 0.784606 |
| 20 | Recall | 0.057058 | 0.059830 | 0.059419 |
| 20 | NDCG | 0.025311 | 0.027186 | 0.026686 |
| 20 | Gini | 0.982519 | 0.939911 | 0.928095 |
| 20 | Coverage | 0.319996 | 0.804765 | 0.853414 |
| 50 | Recall | 0.098762 | 0.101388 | 0.100519 |
| 50 | NDCG | 0.033527 | 0.035359 | 0.034790 |
| 50 | Gini | 0.974126 | 0.935892 | 0.926575 |
| 50 | Coverage | 0.443590 | 0.887902 | 0.920279 |

전체 지표(ARP, APLT, Tail recall 포함)는 [comparison-seed1-2-3.csv](comparison-seed1-2-3.csv), seed 3 원본은 [metrics.csv](metrics.csv)에 있습니다. 모두 테스트 성능이고, 반올림하지 않은 값입니다.

| 항목 | seed 1 (`session_K`) | seed 2 | seed 3 (이 폴더) |
|---|---:|---:|---:|
| 최적 epoch (0부터) | 9 | 34 | 54 |
| 최적 valid NDCG@20 | 0.0258 | 0.0258 | 0.0256 |
| 학습한 epoch 수 / 종료 epoch | 35 / 34 | 60 / 59 | 80 / 79 |
| 학습 시간 | 약 8시간 8분 | 학습 12시간 33분 (최종 시도) | 학습 63,421초(17시간 37분) + 검증 419초, 벽시계 17시간 46분 |
| 편집된 train 건수 / 삭제 | 892,553 / 46,976 | 892,553 / 46,976 | 892,553 / 46,976 |
| 편집된 train SHA-256 | `4851e5d94d77c0b1…` | `0aa628b922eea3d5…` | `6ca55a75824f2458…` (전체: [edited-train-sha256.json](edited-train-sha256.json)) |
| `sequences.py` | 원본 (패치 불필요) | 패치 적용 | **패치 적용** |
| 평가된 사용자 | 150,777 | 150,777 | 150,777 |

seed 3의 검증 NDCG@20 경과(5 epoch마다):

| epoch | 4 | 9 | 14 | 19 | 24 | 29 | 34 | 39 | 44 | 49 | 54 | 59 | 64 | 69 | 74 | 79 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| valid | 0.0229 | 0.0256 | 0.0255 | 0.0253 | 0.0254 | 0.0254 | 0.0256 | 0.0255 | 0.0253 | 0.0256 | **0.0256** | 0.0254 | 0.0252 | 0.0255 | 0.0255 | 0.0253 |

- RecBole 조기 종료는 동점도 개선으로 세기 때문에 epoch 9, 34, 49, 54의 0.0256이 모두 개선으로 처리되어 카운터가 초기화됐습니다. 최적은 마지막 동점인 epoch 54이고, epoch 59~79의 개선 없는 검증 5번 연속으로 epoch 79에서 멈췄습니다.
- 검증 점수는 4자리로 반올림된 값이라 동점이 실제로 같은 값이라는 뜻은 아닙니다. 검증 NDCG@20이 거의 평평해서(0.0252~0.0256) 최적 epoch가 seed마다 9, 34, 54로 크게 달랐고, 종료 epoch와 학습 시간도 따라서 달라졌습니다.
- 최적 체크포인트 시점이 seed마다 다르므로 위 테스트 지표 차이에는 체크포인트 시점 차이도 섞여 있습니다.

## `sequences.py` 패치 (필수)

random_drop 5%를 seed 3으로 만들면 train 이력이 **전부** 지워지는 사용자 4명이 생기고(seed 2는 8명, seed 1은 0명), 동결된 `validate()`가 학습 전에 실패합니다. 세션 G의 `sequences.py.diff`를 런타임 코드에 적용했습니다. 패치 내용과 seed 1 동일성 확인은 [seed 2 README](../extension_K_seed2/README.md)의 같은 절에 있습니다.

- **패치 전후 sha256 앞 16자리:** 원본(커밋 `9cf11dd`) `48a80aac6413a2c3` → 패치 `01a3f269722254d2`. 원본은 런타임 폴더에 `sequences.py.orig-9cf11dd`로 백업했습니다.
- **seed 3 확인:** 패치 없이는 `validate()`가 "4명이 평가에서 빠진다"며 실패하고, 패치 후 train 741,780 / valid 150,773 / test 150,777행으로 통과합니다. 학습 로그에도 이 행 수가 찍혀 있습니다. 근거: [code-change/sequences-patch-check.json](code-change/sequences-patch-check.json)(seed 1·2·3 전체 확인 결과)와 [code-change/sequences.py.diff](code-change/sequences.py.diff).
- 이 패치는 런타임 파일이라 Git으로 추적되지 않으므로, 재현하려면 위 diff를 원본에 적용하세요.

## 조건

- **데이터:** Amazon Reviews 2023 `Baby_Products`, 5-core leave-last-out. 사용자 150,777명, 상품 36,013개, train 939,529 / valid 150,777 / test 150,777건. 데이터 해시는 `session_K`의 [data-sha256.json](data-sha256.json)과 같습니다.
- **random_drop:** 예산 5% = 46,976건을 모두 제거. 편집 소스는 `yunji` 커밋 `2749d9c4`([provenance](manifests/random_drop-s3.provenance.json)).
- **학습 설정:** seed 3, 최대 300 epochs, 검증 5 epoch마다, stopping_step 4, valid NDCG@20 기준 최적 모델. SASRec: CE 손실, hidden 64, 2층, 최대 길이 50, 배치 2048. 나머지는 동결된 config 그대로입니다. 전체 설정은 [resolved-config.txt](resolved-config.txt).
- **학습 코드:** `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`(위 `sequences.py` 패치만 다름).
- **실행 환경:** CPU 4코어, RAM 15GiB, GPU 없음. 패키지는 [environment.txt](environment.txt). seed 2와 같은 환경이며 seed 1 환경과의 차이는 PyTorch의 `+cpu` 표기뿐입니다.
- **실행 환경 변경(jemalloc):** `LD_PRELOAD=libjemalloc.so.2`, `MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`. CE 학습의 page fault 지연을 막는 실행 환경만의 변경이고 모델·데이터·설정은 바뀌지 않습니다.
- **실행기:** seed 2 폴더의 [run_chain_K.sh](../extension_K_seed2/run_chain_K.sh)가 `run_experiments.py --shard K --seed N --device cpu`로 seed 2 → 3을 한 번에 하나씩 돌렸습니다. seed 3은 UTC 2026-11-20 12:53에 시작해 2026-11-21 06:40에 끝났습니다.

## 파일과 가중치

- [manifests/](manifests/), [logs/](logs/), [training-status.json](training-status.json), [data-meta.json](data-meta.json), [weights.json](weights.json)
- **가중치와 top-50은 Git에 올리지 않았습니다.** 체크포인트(`SASRec-Nov-20-2026_12-54-46.pth`, epoch 54 저장)와 `topk.csv`(323MB)는 이 클라우드 머신에만 있고, 이름·크기·SHA-256과 상태(`not_uploaded`)만 [weights.json](weights.json)에 기록했습니다.
