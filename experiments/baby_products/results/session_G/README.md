# Session G · Baby Products uniform_prune × SASRec 최종 결과

담당 run uniform_prune × SASRec(seed 1) 1개의 학습, 최적 체크포인트 복원, 사용자 150,777명의 top-50 추천 생성, K=10/20/50 평가가 모두 성공했습니다(exit 0). 최종 실행 전에 실패 1회와 의도적 중단 1회가 있었고, 로그를 모두 보존했습니다(아래 실행 이력 참고). uniform_prune × BPR·LightGCN은 세션 E 담당이라 이 세션에서 학습하지 않았습니다.

## 테스트 지표

| K | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.037665 | 0.020638 | 901.173820 | 0.034168 | 0.986977 | 0.239219 | 0.002782 |
| 20 | 0.057383 | 0.025589 | 807.880012 | 0.039080 | 0.982502 | 0.316830 | 0.004875 |
| 50 | 0.099710 | 0.033928 | 672.791450 | 0.046426 | 0.973738 | 0.438564 | 0.009683 |

반올림하지 않은 전체 지표는 [metrics.csv](metrics.csv)에 있습니다. `n_users_ranked`와 `n_users_with_truth`는 둘 다 150,777입니다.

| 학습한 epoch 수 | 최적 epoch (0부터 시작) | 최적 valid NDCG@20 | 최종 실행 소요 |
|---:|---:|---:|---|
| 35 | 9 | 0.0258 | 약 9시간 (12:33–21:31 UTC) |

| 검증 epoch | 4 | 9 | 14 | 19 | 24 | 29 | 34 |
|---|---:|---:|---:|---:|---:|---:|---:|
| valid NDCG@20 | 0.0232 | **0.0258** | 0.0254 | 0.0256 | 0.0255 | 0.0254 | 0.0256 |

RecBole은 `cur_step > stopping_step`일 때 멈춥니다. 그래서 개선 없는 검증이 5번 연속 나온 epoch 34에서 학습을 끝냈습니다. jemalloc을 쓴 상태에서 epoch당 학습 시간은 약 15분(884–949초), 검증은 약 28초였습니다.

## 가이드와 다르게 한 점

### 1. SASRec 시퀀스 생성 코드를 `9a6af50` 버전으로 교체

- **원인:** uniform_prune(46,976건 제거)로 사용자 4명의 train 3건이 모두 지워졌습니다. 4명 모두 5-core 조건을 정확히 채우는 사용자(전체 5건 = train 3 + valid 1 + test 1)였고, 기대값은 약 6명입니다.
- **증상:** 동결 코드 `method/coserec@9cf11dd`의 `build_sequences`는 train 이력이 있는 사용자만 순회합니다. 그래서 이 4명의 test 시퀀스가 만들어지지 않았고, `validate()`가 학습 전에 실행을 멈췄습니다([attempt1 로그](logs/uniform_prune-5pct-SASRec-s1.attempt1-failed.log)).
- **조치:** uniform_prune 작성자의 수정 커밋 `9a6af50`(`sources.json`의 `yeji`)에 있는 `src/sequences.py`를 이 머신의 `runs/baby_products/code/method_coserec/src/`에만 적용했습니다. 차이는 [code-change/sequences.py.diff](code-change/sequences.py.diff)에 있습니다.
- **검증:**
  - baseline 시퀀스는 수정 전과 후가 완전히 같습니다.
  - uniform_prune 시퀀스는 기존 행이 모두 같고, 빠졌던 test 행 4개만 추가됩니다(150,773 → 150,777).
- **영향 범위:**
  - B(random_drop)에는 train이 0건이 된 사용자가 없습니다.
  - H·I(repeat_add, random_add)는 상호작용을 추가만 하므로 이 문제가 생기지 않습니다.
  - BPR·LightGCN은 `sequences.py`를 쓰지 않고 test 사용자 전체를 추천 대상으로 삼으므로 영향이 없습니다.

### 2. jemalloc 메모리 할당기 (작업 K 공유 설정)

- `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2`
- `MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`
- glibc에서는 10초당 page fault가 약 215만 회, sys 시간이 11초였습니다. jemalloc 적용 후에는 둘 다 0입니다.
- epoch 0 학습 시간이 1,466초에서 934초로 약 36% 줄었습니다.
- 두 경우 epoch 0의 train loss가 3408.5767로 같아서, 할당기를 바꿔도 계산 결과는 같다는 것을 확인했습니다.
- 실행 명령, 학습 설정, 데이터는 바꾸지 않았습니다.

## 실행 이력

| 시도 | 시각 (UTC) | 결과 | 로그 |
|---|---|---|---|
| 1 | 11:40 | 시퀀스 검증 실패, 학습 전 종료 | [attempt1](logs/uniform_prune-5pct-SASRec-s1.attempt1-failed.log) |
| 2 | 11:49 | 수정 적용·glibc. epoch 0 완료(1,466초) 후 epoch 1 도중 jemalloc 적용을 위해 중단 | [attempt2](logs/uniform_prune-5pct-SASRec-s1.attempt2-glibc-killed.log) |
| 3 | 12:33–21:31 | jemalloc, 완료 | [최종](logs/uniform_prune-5pct-SASRec-s1.log) |

[training-status.json](training-status.json)의 `started`는 시도 3 기준입니다. 이 경위는 `note`에도 적었습니다.

## 데이터·학습 조건과 출처

- **데이터:** Amazon Reviews 2023 `Baby_Products`, 공식 5-core leave-last-out 분할입니다.
  - 사용자 150,777명, 상품 36,013개
  - train 939,529건 / valid 150,777건 / test 150,777건
  - [data-sha256.json](data-sha256.json)은 세션 A·D와 같습니다.
- **uniform_prune 편집:** 예산 46,976건을 모두 사용해 train이 892,553건이 됐습니다. 출처는 [provenance](manifests/uniform_prune-s1.provenance.json)이고, 편집된 train의 해시는 [edited-train-sha256.json](edited-train-sha256.json)에 있습니다.
- **학습 설정:**
  - seed 1, 최대 300 epochs, eval_step=5, stopping_step=4
  - valid NDCG@20 기준으로 모델을 고르고, 평가는 전체 상품을 대상으로 했습니다.
  - SASRec config는 동결본 그대로입니다(CE loss, MAX_ITEM_LIST_LENGTH=50, hidden 64).
- **환경:**
  - CPU 4코어(Intel Xeon 2.10GHz, 클라우드 컨테이너), 메모리 15GiB, GPU 없음(`--device cpu`)
  - Python 3.12, PyTorch 2.15.0(PyPI 빌드, CUDA 미사용), RecBole 1.2.1, numpy 2.5.4, pandas 3.1.1
- **실행 커밋:** `youngmin@7d2c5949fb0dafa10e5e1c34a56fcdf6bda80765`, `--shard G --device cpu`

## 가중치 보관

체크포인트는 약 28MiB이고, 상세 정보는 [weights.json](weights.json)에 있습니다. [WEIGHTS_HANDOFF.md](../../WEIGHTS_HANDOFF.md)의 규칙에 따라 `uniform-prune-sasrec.tar.gz`(68,948,045바이트, SHA-256 `bbe8394f71dc25492ad0a7ca9a1067f4802901a298e479fc9632a433c65d24e2`)로 묶었습니다.

패키지 안에 들어 있는 것:
- 가중치 `weights/uniform-prune-sasrec.pth`
- train, valid, test, item_stats, meta, train_edited
- 실제로 실행한 소스와 config, `pip freeze` 결과
- 지표와 로그
- 파일별 SHA-256을 담은 `MANIFEST.json`

top-50 원본 CSV(약 308MiB)는 패키지에서 뺐습니다.

**외부 보관 상태:** Google Drive 업로드는 아직 끝나지 않았습니다. 업로드를 마치고 다시 내려받아 체크섬을 확인하면 이 섹션에 링크를 적겠습니다.
