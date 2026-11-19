# KuaiRand-Pure · Session K · random_drop × SASRec (pure-v1)

**상태: 완료(`completed`) · pure-v1 잠금 run, seed 1 한 건.** 학습, 점수 생성, 평가가 모두 성공했습니다(`training_completed`, `evaluation_completed` true, `exit_code` 0). 단일 seed 결과라 seed 간 유의성은 주장하지 않습니다.

## 결과 (random_drop × SASRec, seed 1)

lock `4e48c342…`, 잠금 코드 커밋 `86fe0d8f…`, 입력 서명 `b7b1778d…`, 편집 train `e8fdce98…`(예산 24,446건 전부 삭제)로 실행했습니다. 전체 지표는 [random_drop-SASRec-s1.metrics.csv](random_drop-SASRec-s1.metrics.csv), 실행 정보는 [random_drop-SASRec-s1.manifest.json](random_drop-SASRec-s1.manifest.json)에 있습니다.

- **학습:** 최적 epoch 55(valid GAUC 0.58961), epoch 80에서 조기 종료(비개선 5회 연속, pure-v1의 엄격한 개선 규칙). epoch당 학습 371~504초(평균 415초), 검증은 회당 약 8초입니다.
- **이벤트 반응 예측 (노출 이벤트의 is_click 예측):**

| 평가 소스 | pooled AUC | 사용자 가중 AUC (GAUC) | macro AUC | 지원 이벤트 / 사용자 |
|---|---:|---:|---:|---|
| standard_valid (모델 선택용) | 0.6060 | 0.5896 | 0.5887 | 81,957 / 64,141 |
| standard_test | 0.5980 | 0.5813 | 0.5823 | 270,957 / 257,169 |
| random_test | 0.5982 | 0.6276 | 0.6286 | 1,001,763 / 935,934 |

  지원 이벤트는 평가 대상 전체, 두 번째 수는 GAUC 계산에 쓰인 이벤트입니다. 제외된 사용자·이벤트 수와 tab별 AUC는 [metrics.json](random_drop-SASRec-s1.metrics.json)에 있습니다.
- **노출 후보 안 순위 (unique 노출 후보, any-positive):**

| 평가 소스 | Recall@10 / @20 / @50 | NDCG@10 / @20 / @50 | 사용자 수 |
|---|---|---|---:|
| standard_test | 0.837 / 0.961 / 0.998 | 0.736 / 0.784 / 0.801 | 20,967 |
| random_test | 0.570 / 0.761 / 0.915 | 0.482 / 0.543 / 0.597 | 19,806 |

  사용자마다 실제로 노출된 소수의 후보 안에서 매긴 순위이므로 전체 상품 검색 성능이 아닙니다(PROTOCOL 6절). 후보 수 중앙값은 standard_test 9개, random_test 21개입니다.
- **전체 vocabulary top-50 추천의 인기 집중도 (ARP / APLT / Gini / Coverage):** @10 899.7 / 0.089 / 0.932 / 0.525, @20 826.7 / 0.098 / 0.919 / 0.605, @50 698.4 / 0.121 / 0.893 / 0.730. 이 지표 개선만으로 선호 예측이 좋아졌다고 보지 않습니다.
- **해석 주의:**
  - 이 숫자는 같은 시드의 baseline SASRec(세션 L)이나 다른 기법과의 비교 없이 단독으로는 random_drop의 효과를 말해 주지 않습니다. 비교는 B의 감사에서 같은 백본·같은 평가 소스끼리 합니다.
  - standard_test와 random_test는 사용자·시점·시나리오가 달라 한 숫자로 합치지 않았고, 두 값의 차이를 인과 효과로 읽지 않습니다. AUC는 모두 0.5보다 약간 높은 수준입니다.
  - random_drop은 uniform_prune과 같은 균등 삭제 분포의 다른 구현입니다. 서로 다른 정제 원리로 해석하지 않습니다.
- **검증 점수 경과** (5 epoch마다, GAUC): 5 0.5835, 10 0.5849, 15 0.5853, 20 0.5861, 25 0.5871, 30 0.5864, 35 0.5867, 40 0.5866, 45 0.5886, 50 0.5873, **55 0.5896**, 60 0.5879, 65 0.5891, 70 0.5893, 75 0.5865, 80 0.5887. epoch 25까지는 매 검증마다 올랐고, 30~40에서 3번 연속 오르지 않았지만 epoch 45와 55에서 다시 최고를 갱신했습니다. 그때마다 종료가 25 epoch씩 밀려 epoch 80까지 갔습니다.
- **가중치:** 최적 체크포인트 `best.pth`(sha256 `1e5ec58e…`)는 이 컨테이너의 runtime에만 있고 `not_uploaded`입니다. 점수 원본과 top-50 CSV도 같습니다.

## 편집 train 해시 확인 (B와의 일치)

편집 train sha256은 `e8fdce9845e7d0819e1ef2ce57a3c46efcd64e22e556a3a751ba39a8b2b302c9`이고 lock의 `random_drop/train_edited.csv`와 같습니다. 세션 D·F의 사전 점검도 같은 값을 독립적으로 재현했습니다. **B의 Pure 결과는 아직 `youngmin`에 없어서 B의 manifest와 직접 대조하지는 못했습니다.** B의 결과가 올라오면 `edited_train_sha256`을 비교해야 합니다.

편집 내용: 삭제 24,446건(남은 이벤트 464,481건, unique pair 459,610개), `future_inputs_read` 비어 있음, 이력이 0이 된 사용자 3명, 비활성 아이템 22개(활성 7,061개). 이 3명도 평가 대상에서 빠지지 않고 점수 0으로 처리됩니다(PROTOCOL 3절). vocabulary는 항상 7,083개입니다.

## 실행 이력 (3번 시도)

| 시도 | 기간 (UTC) | 결과 |
|---|---|---|
| 1 | 2026-11-16 04:08 ~ 05:41 | 컨테이너 재시작으로 epoch 13에서 중단 ([attempt1-interrupted 로그](random_drop-SASRec-s1.attempt1-interrupted.log.txt), [epoch 기록](random_drop-SASRec-s1.attempt1-interrupted.epochs.csv)) |
| 2 | 2026-11-16 10:17 ~ 14:17 | 컨테이너가 멈춰 epoch 30 검증 직후 중단 ([로그](random_drop-SASRec-s1.attempt2-interrupted.log.txt), [epoch 기록](random_drop-SASRec-s1.attempt2-interrupted.epochs.csv)). 이후 약 39시간 꺼져 있었음 |
| 3 | 2026-11-18 05:27 ~ 14:43 | 완료. 위 결과가 이 시도의 것 (약 9시간 16분) |

- 러너는 끝나지 않은 run을 처음부터 다시 시작하며, 세 시도 모두 같은 lock, 코드, 입력으로 실행했습니다. 시도 1은 epoch 10까지, 시도 2는 epoch 30까지의 검증 점수와 loss가 세 번째 시도와 소수점 끝까지 같아서 이 run은 재현됩니다.
- 끊긴 시도의 기록은 결과가 아니라 참고용입니다. 첫 두 시도는 검증 점수가 최고를 갱신하던 중이었기 때문에, 중단된 기록만 보고 최적 epoch를 말할 수 없습니다.
- manifest의 `code_commit`은 실행 시작 시점의 작업 브랜치 HEAD이며, 락이 검사한 코드는 `locked_code_commit` `86fe0d8f…`입니다. 시작 전에 `protocol_lock.py verify`가 통과했습니다.
- manifest의 `outputs`에는 중단된 시도에서 남은 `attempt*-interrupted.*` 파일도 들어 있습니다(실행 폴더의 파일을 그대로 훑은 결과이며 완료 결과와 무관).

## 실행 환경

[environment.json](environment.json)에 기록했습니다.

- CPU 4코어(Intel Xeon), RAM 15GiB, GPU 없음, `--device cpu`, 스레드 4개. 최고 RSS 약 3.4GiB(3,560,848KiB).
- Python 3.12.3, torch 2.15.0+cpu, RecBole 1.2.1, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1 (`.venv-pure`)
- **jemalloc을 썼습니다.** `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2`, `MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`. CE 학습이 배치마다 큰 텐서를 할당하는데, 이 설정은 OS에 반납하지 않아 page fault와 sys 시간을 거의 0으로 만듭니다(PROTOCOL 5절의 실행 환경 변경 기록). 모델·데이터·설정에는 영향이 없습니다.
- **torch 고정 버전:** 락이 `torch==2.15.0+cpu`를 요구하는데 `download.pytorch.org`가 프록시에서 403이었습니다. 같은 파일을 `download-r2.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl`에서 받아 `--no-deps`로 설치했습니다(TLS 검증은 그대로).

## 사전 점검 (lock 발행 전)

- 원본 `KuaiRand-Pure.tar.gz`(47,432,272 bytes)의 MD5 `0820331067a3784d9691136f772b35a7`가 PROTOCOL과 일치합니다. CSV 6개의 SHA-256을 확인했고 행 수가 공식 수치와 같습니다.
- 공통 `prepare.py`와 `apply_methods.py`를 돌려 lock의 입력 해시 26개를 모두 재현했습니다(불일치 0).
- 시간 경계: 원본 `date`는 UTC+8 기준 `time_ms`와 99.2%만 일치하고, train과 valid 경계에서 `time_ms`가 겹칩니다(A의 lock 문서에 기록된 사항). `date`를 기준으로 그대로 따랐습니다.

## 이 결과와 별도로 끝난 것 (락 밖)

같은 머신에서 학습 seed 2, 3 확장(`seed_extension/run_seed_extension.py --session K`)을 마쳤습니다. 결과는 [../extension_K_seed2/](../extension_K_seed2/README.md), [../extension_K_seed3/](../extension_K_seed3/README.md)에 있고 둘 다 `completed`입니다. 이는 protocol-lock과 L 검증 밖이며, **이 18개 표나 위 결과에 합치지 않습니다.**
