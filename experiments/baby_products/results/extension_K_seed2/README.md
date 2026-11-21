# 확장 K · Baby Products random_drop × SASRec, seed 2

random_drop × SASRec(예산 5%)의 **seed 2** 한 run이 학습, 최적 체크포인트 복원, 사용자 150,777명의 top-50 추천 생성, K=10/20/50 평가까지 모두 성공했습니다(exit 0). seed 3은 이 run이 끝난 뒤 같은 체인으로 이어서 돌고 있고, 결과는 `extension_K_seed3/`에 따로 넣습니다.

## 이 결과의 위치와 한계

- **고정된 seed 1 표와 별개인 확장입니다.** seed 1 결과(`session_K`)는 건드리지 않았고, 이 결과를 그 표에 합치지 않았습니다.
- **편집 seed와 모델 seed가 함께 바뀝니다.** `--seed 2`는 random_drop의 삭제 대상 추첨과 SASRec의 초기화·배치 추출에 같이 쓰입니다. 그래서 두 요인을 분리할 수 없고, 아래 차이가 어느 쪽에서 왔는지는 이 실험으로 알 수 없습니다.
- **seed 3개로 유의성을 주장하지 않습니다.** seed 1·2·3은 점 추정 3개일 뿐입니다. 같은 backbone·같은 예산에서 seed만 바뀌어도 지표가 이만큼 움직인다는 변동 크기를 보여 주는 용도입니다.

## seed 1과 나란히 비교

| K | 지표 | seed 1 | seed 2 | 차이(seed 2−1) |
|---:|---|---:|---:|---:|
| 10 | Recall | 0.037181 | 0.039986 | +0.002805 |
| 10 | NDCG | 0.020319 | 0.022205 | +0.001886 |
| 10 | Gini | 0.986770 | 0.940108 | -0.046662 |
| 10 | Coverage | 0.244467 | 0.724461 | +0.479993 |
| 20 | Recall | 0.057058 | 0.059830 | +0.002772 |
| 20 | NDCG | 0.025311 | 0.027186 | +0.001876 |
| 20 | Gini | 0.982519 | 0.939911 | -0.042608 |
| 20 | Coverage | 0.319996 | 0.804765 | +0.484769 |
| 50 | Recall | 0.098762 | 0.101388 | +0.002626 |
| 50 | NDCG | 0.033527 | 0.035359 | +0.001831 |
| 50 | Gini | 0.974126 | 0.935892 | -0.038235 |
| 50 | Coverage | 0.443590 | 0.887902 | +0.444312 |

전체 지표(ARP, APLT, Tail recall 포함)는 [comparison-seed1-vs-seed2.csv](comparison-seed1-vs-seed2.csv), seed 2 원본은 [metrics.csv](metrics.csv)에 있습니다. 둘 다 테스트 성능이고, 반올림하지 않은 값입니다.

| 항목 | seed 1 (`session_K`) | seed 2 (이 확장) |
|---|---:|---:|
| 최적 epoch (0부터) | 9 | 34 |
| 최적 valid NDCG@20 | 0.0258 | 0.0258 |
| 학습한 epoch 수 | 35 (epoch 34에서 종료) | 60 (epoch 59에서 종료) |
| 학습 시간 | 약 8시간 8분 (마지막 시작 후) | 학습 45,211초(12시간 33분) + 검증 305초, 마지막 시작부터 평가까지 벽시계 12시간 41분 |
| 편집된 train 건수 / 삭제 | 892,553 / 46,976 | 892,553 / 46,976 |
| 편집된 train SHA-256 | `4851e5d94d77c0b1…` | `0aa628b922eea3d5…` (전체: [edited-train-sha256.json](edited-train-sha256.json)) |
| `sequences.py` | 원본 (패치 불필요) | **패치 적용** (아래) |
| 평가된 사용자 | 150,777 | 150,777 |

검증 NDCG@20 경과(5 epoch마다):

| epoch | 4 | 9 | 14 | 19 | 24 | 29 | 34 | 39 | 44 | 49 | 54 | 59 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| valid NDCG@20 | 0.0237 | 0.0258 | 0.0257 | 0.0258 | 0.0256 | 0.0256 | **0.0258** | 0.0255 | 0.0254 | 0.0257 | 0.0255 | 0.0257 |

- RecBole 조기 종료는 동점도 개선으로 세므로, epoch 19와 34의 0.0258은 모두 개선으로 처리되어 카운터가 초기화됐습니다. 최적은 마지막 동점인 epoch 34이고, epoch 39~59의 개선 없는 검증 5번 연속으로 epoch 59에서 멈췄습니다.
- seed 1은 epoch 9가 최적이었고 seed 2는 epoch 34가 최적입니다. 지표 차이에는 이 체크포인트 시점 차이도 섞여 있으므로 해석에 주의가 필요합니다.
- 검증 점수는 4자리로 반올림된 값이라 동점이 실제로 같은 값이라는 뜻은 아닙니다.

## `sequences.py` 패치 (필수)

random_drop 5%를 seed 2로 만들면 train 이력이 **전부** 지워지는 사용자 8명이 생기고(seed 3은 4명, seed 1은 0명), 동결된 `validate()`가 학습 전에 실패합니다. 세션 G의 `sequences.py.diff`를 런타임 코드에 적용했습니다.

- **대상 파일:** `runs/baby_products/code/method_coserec/src/sequences.py`(Git에 없는 런타임 복사본). 패치 전 원본(커밋 `9cf11dd`, sha256 앞 16자리 `48a80aac6413a2c3`)은 같은 폴더에 `sequences.py.orig-9cf11dd`로 백업했고, 패치 후는 `01a3f269722254d2`입니다.
- **내용:** train 이력이 지워졌지만 valid 이력이 남은 사용자도 시퀀스 테이블에 넣습니다. diff와 설명은 [code-change/](code-change/)에 있습니다.
- **seed 1 동일성 확인:** seed 1은 패치 전후로 시퀀스 세 테이블(train 741,776 / valid 150,777 / test 150,777)이 완전히 같습니다. seed 1의 기존 결과는 패치와 무관합니다.
- **seed 2:** 패치 없이는 `validate()`가 "8명이 평가에서 빠진다"며 실패하고, 패치 후 train 741,784 / valid 150,769 / test 150,777행으로 통과합니다. 실제 학습 로그에도 이 행 수가 찍혀 있습니다. 근거: [code-change/sequences-patch-check.json](code-change/sequences-patch-check.json), [check_sequences_patch.py](code-change/check_sequences_patch.py).
- 이 패치는 런타임 파일이라 Git으로 추적되지 않으므로, 재현하려면 위 diff를 원본에 적용하세요.

## 실행 이력: 중단된 시도 1

컨테이너가 재시작되어 첫 시도가 epoch 55 학습 중에 끊겼습니다. 학습 재개가 지원되지 않아 epoch 0부터 다시 돌렸고, **결과는 완료된 두 번째 시도 값만** 씁니다.

| 시도 | 시작 (UTC) | 결과 |
|---|---|---|
| 1 | 2026-11-19 11:06 | epoch 55에서 컨테이너 재시작으로 중단 ([로그](logs/random_drop-5pct-SASRec-s2.attempt1-interrupted.log)), 결과로 쓰지 않음 |
| 2 | 2026-11-20 00:12 | 완료, 12:53 종료 ([로그](logs/random_drop-5pct-SASRec-s2.log)) |

- **재현성:** 두 시도에서 겹치는 56개 epoch의 train loss와 11번의 검증 점수가 모두 같습니다([reproducibility-attempt1-vs-final.json](reproducibility-attempt1-vs-final.json)).
- 중단된 시도의 체크포인트(epoch 34 최적 시점)는 결과에 쓰지 않았고 머신의 `runs/baby_products/interrupted/` 아래에 따로 뒀습니다.

## 조건

- **데이터:** Amazon Reviews 2023 `Baby_Products`, 5-core leave-last-out. 사용자 150,777명, 상품 36,013개, train 939,529 / valid 150,777 / test 150,777건. 데이터 해시는 이 머신에서 다시 계산해 `session_K`의 [data-sha256.json](data-sha256.json)과 같음을 확인했습니다.
- **random_drop:** 예산 5% = 46,976건을 모두 제거. 편집 소스는 `yunji` 커밋 `2749d9c4`([provenance](manifests/random_drop-s2.provenance.json)).
- **학습 설정:** seed 2, 최대 300 epochs, 검증 5 epoch마다, stopping_step 4, valid NDCG@20 기준 최적 모델. SASRec: CE 손실, hidden 64, 2층, 최대 길이 50, 배치 2048. 나머지는 동결된 config 그대로입니다. 전체 설정은 [resolved-config.txt](resolved-config.txt).
- **학습 코드:** `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`(위 `sequences.py` 패치만 다름).
- **실행 환경:** CPU 4코어, RAM 15GiB, GPU 없음. 패키지는 [environment.txt](environment.txt)(PyTorch 2.15.0 CPU 빌드, RecBole 1.2.1).
- **실행 환경 변경(jemalloc):** CE 학습이 배치마다 큰 logits를 할당해 page fault로 느려지는 것을 막으려고 `LD_PRELOAD=libjemalloc.so.2`와 `MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`를 썼습니다. 모델·데이터·설정은 바뀌지 않으며 실행 환경만의 변경입니다. seed 1도 같은 설정으로 돌았습니다.
- **경고:** pandas 3의 Copy-on-Write 경고가 로그에 나오지만 결측 셀이 0개라서 결과에는 영향이 없습니다(`session_K`와 같음).
- **실행기:** 이 폴더의 [run_chain_K.sh](run_chain_K.sh)가 `run_experiments.py --shard K --seed N --device cpu`로 seed 2 → 3을 한 번에 하나씩 돌립니다.

## 파일과 가중치

- [manifests/](manifests/), [logs/](logs/), [training-status.json](training-status.json), [data-meta.json](data-meta.json), [weights.json](weights.json)
- **가중치와 top-50은 Git에 올리지 않았습니다.** 체크포인트(`SASRec-Nov-20-2026_00-13-36.pth`, 28,948,631 bytes, epoch 34 저장)와 `topk.csv`(323MB)는 이 클라우드 머신에만 있고, 이름·크기·SHA-256과 상태(`not_uploaded`)만 [weights.json](weights.json)에 기록했습니다.
