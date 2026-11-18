# KuaiRand-Pure · Session K 확장 · random_drop × SASRec, seed 2

**상태: 완료(`completed`) · protocol-lock 밖의 seed 확장.** 학습, 점수 생성, 평가가 모두 성공했습니다(`training_completed`, `evaluation_completed` true, `exit_code` 0). **L의 검증을 받지 않았고 pure-v1의 18개 표에 합치지 않습니다.** 잠긴 18개 run은 seed 1뿐이며(`plan.json`), 이 결과를 표에 넣으려면 seed를 포함한 프로토콜 확장과 L 재검증이 필요합니다.

## 무엇이 seed 1과 다른가

`seed_extension/run_seed_extension.py --session K --seeds 2 3`이 잠긴 `*.py`를 복사해 seed가 들어가는 네 곳만 바꾼 사본으로 실행합니다. 잠긴 코드와 설정, 평가·GAUC 모델 선택·조기 종료 규칙은 그대로입니다. 바뀌는 것은 **편집 표본의 seed와 모델 초기화·음성 샘플링의 seed 둘 다**입니다. 그래서 두 요인의 효과를 분리할 수 없고, seed 3개로 통계적 유의성을 주장하지 않습니다.

| 항목 | seed 1 (잠긴 run) | seed 2 (이 확장) |
|---|---|---|
| 편집 train sha256 | `e8fdce98…` | `da79c566333a583bf349ff44c6493b02037557e8e0bf24500d5b4deb500e37fb` |
| 삭제 / 남은 이벤트 / unique pair | 24,446 / 464,481 / 459,610 | 24,446 / 464,481 / 459,616 |
| 이력이 0이 된 사용자 / 활성 아이템 | 3명 / 7,061개 | 2명 / 7,059개 |
| 데이터·ID mapping·평가 입력 해시 | 같음 | 같음 (seed 1과 일치 확인) |

예산 24,446건(편집 전 양성 이벤트의 5%)을 모두 삭제했고 `future_inputs_read`는 비어 있습니다. 이력이 0이 된 2명도 평가에서 빠지지 않고 점수 0으로 처리됩니다. 편집 표본이 달라서 B와의 편집 train 해시 일치 대상이 아닙니다(해시 대조는 seed 1에만 해당).

## 결과 (seed 2)

전체 지표는 [random_drop-SASRec-s2.metrics.csv](random_drop-SASRec-s2.metrics.csv), 실행 정보는 [random_drop-SASRec-s2.manifest.json](random_drop-SASRec-s2.manifest.json)에 있습니다.

- **학습:** 최적 epoch 45(valid GAUC 0.58958), epoch 70에서 조기 종료(비개선 5회 연속). epoch당 학습 375~453초(평균 395초), 약 7시간 43분(14:44 ~ 22:27 UTC).
- **이벤트 반응 예측 (seed 1과 나란히):**

| 평가 소스 | 지표 | seed 2 | seed 1 |
|---|---|---:|---:|
| standard_valid | GAUC | 0.5896 | 0.5896 |
| standard_test | pooled AUC / GAUC / macro | 0.5979 / 0.5800 / 0.5817 | 0.5980 / 0.5813 / 0.5823 |
| random_test | pooled AUC / GAUC / macro | 0.5987 / 0.6275 / 0.6280 | 0.5982 / 0.6276 / 0.6286 |

  평가 지원은 세 소스 모두 seed 1과 같습니다(이벤트 81,957 / 270,957 / 1,001,763건).
- **노출 후보 안 순위 (any-positive, standard_test / random_test):** Recall@10 0.837 / 0.569, @20 0.961 / 0.762, @50 0.998 / 0.915. NDCG@10 0.736 / 0.481, @20 0.784 / 0.542, @50 0.801 / 0.597. 지원 사용자는 20,967 / 19,806명입니다. 전체 상품 검색 성능이 아닙니다.
- **전체 vocabulary top-50 인기 집중도 (ARP / APLT / Gini / Coverage):** @10 880.9 / 0.088 / 0.935 / 0.486, @20 812.4 / 0.098 / 0.921 / 0.571, @50 687.4 / 0.122 / 0.894 / 0.694. seed 1은 Coverage가 0.525 / 0.605 / 0.730이어서 이 지표만 seed 사이 차이가 비교적 큽니다.
- **검증 점수 경과** (5 epoch마다, GAUC): 5 0.5856, 10 0.5863, 15 0.5862, 20 0.5873, 25 0.5877, 30 0.5879, 35 0.5882, 40 0.5891, **45 0.5896**, 50 0.5896, 55 0.5888, 60 0.5882, 65 0.5880, 70 0.5879. epoch 50의 점수(0.58957)는 최고(0.58958)와 0.00001 차이라서 엄격한 개선 규칙에서 개선으로 세지 않았습니다.
- **해석 주의:** seed 두 개의 숫자가 가깝다는 사실만 보여 주며, 두 값의 차이가 유의한지는 말할 수 없습니다. standard_test와 random_test는 사용자·시점·시나리오가 달라 한 숫자로 합치지 않았고, 차이를 인과로 읽지 않습니다.
- **가중치:** 체크포인트와 점수 원본은 이 컨테이너의 runtime(`runs/kuairand_pure/seed-extension/seed2/`)에만 있고 `not_uploaded`입니다.

## 실행 환경

세션 K의 seed 1과 같은 머신, 같은 환경입니다([../session_K/environment.json](../session_K/environment.json)): CPU 4코어, RAM 15GiB, GPU 없음, torch 2.15.0+cpu, jemalloc 사용. 최고 RSS 약 3.5GiB. 시작 전에 `protocol_lock.py verify`가 통과했습니다. 이 run은 중단 없이 한 번에 끝났습니다.
