# 작업 K · Baby Products random_drop SASRec 최종 결과

담당 random_drop SASRec 한 run이 학습, 최적 체크포인트 복원, 사용자 150,777명의 top-50 추천 생성, K=10/20/50 평가까지 모두 성공했습니다(exit 0). 실패 로그는 없습니다. random_drop BPR·LightGCN은 세션 B 담당이라 이 세션에서 학습하지 않았습니다.

## 테스트 지표

| K | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.037181 | 0.020319 | 922.805037 | 0.035090 | 0.986770 | 0.244467 | 0.003406 |
| 20 | 0.057058 | 0.025311 | 827.739345 | 0.038862 | 0.982519 | 0.319996 | 0.005498 |
| 50 | 0.098762 | 0.033527 | 687.000102 | 0.045246 | 0.974126 | 0.443590 | 0.010395 |

반올림하지 않은 전체 지표는 [metrics.csv](metrics.csv)에 있습니다. 위 표는 테스트 성능이고, 아래 검증 성능과는 다른 값입니다.

| 학습한 epoch 수 | 최적 epoch (0부터 시작) | 최적 valid NDCG@20 | 전체 소요 |
|---:|---:|---:|---|
| 35 | 9 | 0.0258 | 약 8시간 8분 (마지막 시작 후) |

검증 NDCG@20 경과는 다음과 같습니다. 검증은 5 epoch마다 했고, 굵은 값이 최적입니다.

| epoch | 4 | 9 | 14 | 19 | 24 | 29 | 34 |
|---|---:|---:|---:|---:|---:|---:|---:|
| valid NDCG@20 | 0.0231 | **0.0258** | 0.0257 | 0.0256 | 0.0255 | 0.0255 | 0.0254 |

- 개선이 없는 검증이 `stopping_step+1` = 5번 연속 나온 뒤 epoch 34에서 조기 종료됐습니다.
- 학습은 epoch당 약 795~877초, 검증은 회당 약 26~30초였습니다.
- 평가 완료 시각은 2026-11-14 20:06 UTC(2026-11-15 05:06 한국 시간)입니다.

## 학습 속도와 메모리 할당기

세 번 시작했고, 앞의 두 번은 epoch 0이 끝나기 전에 멈췄습니다. 보고한 결과는 세 번째 시작부터 끝까지 한 번에 돈 run입니다.

| 시도 | 시작 (UTC) | 할당기 | 10초당 page fault / sys | 결과 |
|---|---|---|---|---|
| 1 | 11:41 | glibc malloc | 약 256만 회 / 약 4초 | epoch 0 전 중단 ([로그](logs/random_drop-5pct-SASRec-s1.attempt1-glibc-stopped.log)) |
| 2 | 11:54 | jemalloc 기본 설정 | 약 380만 회 / 약 10초 | epoch 0 전 중단 (학습 로그 본문 중간) |
| 3 | 11:58 | jemalloc, 반납 안 함 | 0 / 0초 | 완료 |

- **원인:** CE 손실 때문에 배치마다 상품 36,013개 전체에 대한 logits(2048 × 36,013 ≈ 295MB)와 gradient가 새로 할당됐습니다. glibc는 이 큰 블록을 해제할 때마다 OS에 반납해, 다음 배치에서 커널이 메모리를 다시 0으로 채웠습니다.
- **시도 2:** jemalloc은 기본으로 8MB 넘는 할당을 즉시 반납합니다(`oversize_threshold`). strace로 4초 동안 7.3GB의 `MADV_DONTNEED`를 확인했습니다.
- **최종 설정:**
  - `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2`
  - `MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`
- 최종 설정에서 user 시간은 10초당 약 31초(3.1코어분), RSS는 약 5.6GB였습니다. 학습 명령, 설정, 데이터는 바꾸지 않았습니다.
- **로그:** 학습 로그는 세 시도를 이어서 기록했습니다. 마지막 시도는 `=== restart ... ===` 표시 이후입니다. 경위는 [training-status.json](training-status.json)의 `note`에 있고, `started`는 마지막 시작 시각입니다.

## 데이터·학습 조건과 출처

- **데이터:** Amazon Reviews 2023 `Baby_Products`, 공식 5-core leave-last-out 분할입니다.
  - 사용자 150,777명, 상품 36,013개
  - train 939,529건 / valid 150,777건 / test 150,777건
  - [data-sha256.json](data-sha256.json)의 해시 다섯 개(train, valid, test, item_stats, meta)는 이 머신에서 다시 계산했고, 세션 H와 모두 같습니다.
- **random_drop 편집:**
  - 예산 46,976건을 모두 제거해 train이 892,553건이 됐습니다.
  - 편집 소스는 `yunji`입니다([provenance](manifests/random_drop-s1.provenance.json)).
  - 편집된 train의 해시는 [edited-train-sha256.json](edited-train-sha256.json)에 있고, 세션 B와 같습니다. 그래서 B의 BPR·LightGCN과 같은 입력으로 학습한 결과입니다.
- **학습 설정:**
  - seed 1, 최대 300 epochs, eval_step=5, stopping_step=4
  - valid NDCG@20이 가장 높은 모델을 골랐습니다.
  - SASRec은 `loss_type: CE`, hidden_size 64, n_layers 2, MAX_ITEM_LIST_LENGTH 50, train_batch_size 2048입니다.
  - 나머지 하이퍼파라미터는 동결된 config를 그대로 썼습니다.
- **환경:**
  - CPU 4코어(Intel Xeon @ 2.30GHz, 클라우드 컨테이너), 메모리 15GiB, GPU 없음(`--device cpu`)
  - Python 3.12, PyTorch 2.15.0(PyPI 빌드, CUDA 미사용), RecBole 1.2.1, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1
  - 전체 패키지 목록은 [environment.txt](environment.txt)에 있습니다.
- **경고:** pandas 3의 Copy-on-Write 경고(`ChainedAssignmentError`, RecBole `fillna(inplace=True)`)가 출력됐습니다. train_edited, valid, test 모두 결측 셀이 0개라서 결과에는 영향이 없습니다.
- **학습 코드:** `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 동결된 코드로 학습했습니다.
- **세션 G의 `sequences.py` 수정과의 관계:**
  - 이 run은 수정 전 동결 코드를 그대로 썼습니다.
  - 그 문제는 train 이력이 전부 지워진 사용자에게만 생깁니다. random_drop은 상호작용을 지우는 기법이라 직접 확인했습니다.
  - 편집 후 train에 사용자 150,777명이 모두 남아 있어 해당 사용자는 0명입니다. 실제로 150,777명 전원이 평가됐습니다(`n_users_ranked`).
- **실행 기록:** 큐는 `youngmin` `51da0c0`에서 `--shard K --device cpu`로 시작했습니다.
- **함께 보관한 파일:** [manifests/](manifests/), [logs/](logs/), [training-status.json](training-status.json), [data-meta.json](data-meta.json)

## top-50 추천과 편집된 train

[outputs/](outputs/)에 `topk.csv`(323MB, 7,538,850행 = 150,777명 × 50)와 `train_edited.csv`(52MB)를 xz로 묶어 넣었습니다. 압축 후 34.5MB라 조각 하나(`part00`)입니다. Git LFS나 토큰 없이 받을 수 있습니다.

저장소 루트에서 다음처럼 복원합니다.

```bash
O=experiments/baby_products/results/session_K/outputs
cat $O/random-drop-sasrec-outputs.tar.xz.part[0-9][0-9] > random-drop-sasrec-outputs.tar.xz
sha256sum random-drop-sasrec-outputs.tar.xz   # $O/random-drop-sasrec-outputs.tar.xz.sha256 과 비교
mkdir -p session_K_outputs && tar -C session_K_outputs -xJf random-drop-sasrec-outputs.tar.xz
(cd session_K_outputs && sha256sum -c ../$O/contents.sha256)
```

커밋 전에 조각을 다시 합쳐 풀어 보고, 압축본과 두 파일의 SHA-256이 모두 일치하는 것을 확인했습니다.

## 가중치

체크포인트는 Git에 올리지 않았습니다.

- **원본 체크포인트:** `SASRec-Nov-14-2026_11-59-26.pth`, 28,948,631 bytes, epoch 9에서 저장했습니다.
- 파일명, 크기, SHA-256은 [weights.json](weights.json)에 있습니다.
- 이 체크포인트는 작업 K 클라우드 머신에만 있습니다. [WEIGHTS_HANDOFF.md](../../WEIGHTS_HANDOFF.md)의 패키지(`random-drop-sasrec.tar.gz`)는 아직 만들지 않았습니다.
