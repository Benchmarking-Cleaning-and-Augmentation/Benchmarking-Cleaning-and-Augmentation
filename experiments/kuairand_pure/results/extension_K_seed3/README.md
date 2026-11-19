# KuaiRand-Pure · Session K 확장 · random_drop × SASRec, seed 3

**상태: 완료(`completed`) · protocol-lock 밖의 seed 확장.** 학습, 점수 생성, 평가가 모두 성공했습니다(`training_completed`, `evaluation_completed` true, `exit_code` 0). **L의 검증을 받지 않았고 pure-v1의 18개 표에 합치지 않습니다.** 잠긴 18개 run은 seed 1뿐이며(`plan.json`), 이 결과를 표에 넣으려면 seed를 포함한 프로토콜 확장과 L 재검증이 필요합니다.

## 무엇이 seed 1, 2와 다른가

[seed 2 확장](../extension_K_seed2/README.md)과 같은 방식입니다. `seed_extension/run_seed_extension.py --session K --seeds 3`이 잠긴 `*.py`를 복사해 seed가 들어가는 곳만 바꾼 사본으로 실행합니다. 잠긴 코드와 설정, 평가·GAUC 모델 선택·조기 종료 규칙은 그대로입니다. 바뀌는 것은 **편집 표본의 seed와 모델 초기화·음성 샘플링의 seed 둘 다**입니다. 그래서 두 요인의 효과를 분리할 수 없고, seed 3개로 통계적 유의성을 주장하지 않습니다.

| 항목 | seed 1 (잠긴 run) | seed 2 | seed 3 (이 확장) |
|---|---|---|---|
| 편집 train sha256 | `e8fdce98…` | `da79c566…` | `51a9c9c1da70702196453fcc75850240d6f2f4ec75df2c20a060341634b41a58` |
| 삭제 / 남은 이벤트 / unique pair | 24,446 / 464,481 / 459,610 | 24,446 / 464,481 / 459,616 | 24,446 / 464,481 / 459,630 |
| 이력이 0이 된 사용자 / 활성 아이템 | 3명 / 7,061개 | 2명 / 7,059개 | 5명 / 7,058개 |
| 데이터·ID mapping·평가 입력 해시 | — | seed 1과 일치 | seed 1과 일치 (lock의 입력 서명 `b7b1778d…` 동일) |

예산 24,446건(편집 전 양성 이벤트의 5%)을 모두 삭제했고 `added`는 0, `future_inputs_read`는 비어 있습니다. 이력이 0이 된 5명도 평가에서 빠지지 않고 점수 0으로 처리됩니다. 편집 표본이 달라서 B와의 편집 train 해시 일치 대상이 아닙니다(해시 대조는 seed 1에만 해당).

## 결과 (seed 3)

전체 지표는 [random_drop-SASRec-s3.metrics.csv](random_drop-SASRec-s3.metrics.csv), 실행 정보는 [random_drop-SASRec-s3.manifest.json](random_drop-SASRec-s3.manifest.json)에 있습니다.

- **학습:** 최적 epoch 75(valid GAUC 0.59157), epoch 100에서 조기 종료(비개선 5회 연속). epoch당 학습 407~459초(평균 427초), 검증은 회당 약 8~9초. 전체 약 11시간 55분(2026-11-19 00:58 ~ 12:53 UTC, 점수 생성·평가 포함).
- **이벤트 반응 예측 (seed 1, 2와 나란히):**

| 평가 소스 | 지표 | seed 3 | seed 2 | seed 1 |
|---|---|---:|---:|---:|
| standard_valid | GAUC | 0.5916 | 0.5896 | 0.5896 |
| standard_test | pooled AUC / GAUC / macro | 0.6012 / 0.5820 / 0.5827 | 0.5979 / 0.5800 / 0.5817 | 0.5980 / 0.5813 / 0.5823 |
| random_test | pooled AUC / GAUC / macro | 0.6036 / 0.6276 / 0.6281 | 0.5987 / 0.6275 / 0.6280 | 0.5982 / 0.6276 / 0.6286 |

  평가 지원은 세 소스 모두 seed 1, 2와 같습니다(이벤트 81,957 / 270,957 / 1,001,763건).
- **노출 후보 안 순위 (any-positive, standard_test / random_test):** Recall@10 0.837 / 0.570, @20 0.961 / 0.761, @50 0.998 / 0.915. NDCG@10 0.736 / 0.483, @20 0.784 / 0.543, @50 0.801 / 0.598. 지원 사용자는 20,967 / 19,806명입니다. 전체 상품 검색 성능이 아닙니다.
- **전체 vocabulary top-50 인기 집중도 (ARP / APLT / Gini / Coverage):** @10 842.7 / 0.111 / 0.922 / 0.572, @20 790.6 / 0.115 / 0.910 / 0.657, @50 676.4 / 0.133 / 0.884 / 0.771. 이 지표는 seed 사이 차이가 큰 편입니다(seed 1 Coverage 0.525 / 0.605 / 0.730, seed 2 0.486 / 0.571 / 0.694).
- **검증 점수 경과** (5 epoch마다, GAUC): 5 0.5843, 10 0.5846, 15 0.5878, 20 0.5858, 25 0.5869, 30 0.5885, 35 0.5890, 40 0.5887, 45 0.5905, 50 0.5899, 55 0.5895, 60 0.5902, 65 0.5907, 70 0.5913, **75 0.5916**, 80 0.5894, 85 0.5897, 90 0.5897, 95 0.5910, 100 0.5907. epoch 45, 75에서 최고를 갱신할 때마다 종료가 25 epoch씩 밀렸습니다.
- **해석 주의:** 세 seed의 숫자는 서로 가깝지만 seed 3의 standard_test pooled AUC(0.6012)와 random_test pooled AUC(0.6036)는 seed 1, 2(0.598~0.599)보다 조금 높습니다. 편집 표본과 모델 seed가 함께 바뀌어 원인을 나눌 수 없고, 이 차이가 유의한지는 말할 수 없습니다. standard_test와 random_test는 사용자·시점·시나리오가 달라 한 숫자로 합치지 않았고, 차이를 인과로 읽지 않습니다.
- **가중치:** 체크포인트(sha256은 manifest의 `checkpoint_sha256`)와 점수 원본은 이 컨테이너의 runtime(`runs/kuairand_pure/seed-extension/seed3/`)에만 있고 `not_uploaded`입니다.

## 실행 이력 (2번 시도)

| 시도 | 기간 (UTC) | 결과 |
|---|---|---|
| 1 | 컨테이너 재시작 전 (시각 기록 없음, 11-19 00:57 UTC 이전) | 컨테이너 재시작으로 epoch 23에서 중단 ([attempt1-interrupted 로그](random_drop-SASRec-s3.attempt1-interrupted.log.txt), [epoch 기록](random_drop-SASRec-s3.attempt1-interrupted.epochs.csv)) |
| 2 | 2026-11-19 00:58 ~ 12:53 | 완료. 위 결과가 이 시도의 것 |

- 러너는 끝나지 않은 run을 처음부터 다시 시작합니다. 두 시도 모두 같은 lock, 코드, 입력으로 실행했습니다.
- 끊긴 시도의 기록은 결과가 아니라 참고용입니다.

## 실행 환경

세션 K의 seed 1, 2와 같은 머신, 같은 환경입니다([../session_K/environment.json](../session_K/environment.json)): CPU 4코어, RAM 15GiB, GPU 없음, torch 2.15.0+cpu, jemalloc 사용. 최고 RSS 약 3.4GiB(3,566,628KiB). 시작 전에 `protocol_lock.py verify`가 통과했습니다.
