# KuaiRand-Pure · 세션 H 추가 seed 2 · repeat_add × SASRec

**상태: 완료(`completed`) · 정식 pure-v1 18개 결과가 아닌 확장 실행.** 학습, 점수 생성, 평가가 모두 성공했습니다(`training_completed`, `evaluation_completed` true). seed 1 결과는 [../session_H/](../session_H/README.md)에 그대로 있고 이 폴더는 건드리지 않았습니다.

## 무엇을 바꿨나

- **훈련 seed만 2로 바꿨습니다.** 같은 ready lock(`4e48c342…`), 같은 잠금 코드(`86fe0d8f…`), 같은 입력과 config로 실행했고, 잠금된 파일은 하나도 수정하지 않았습니다. 세션 L의 `extension_L/run_seed.py`를 repeat_add로 바꾼 [extension_H/run_seed.py](../../extension_H/run_seed.py)가 같은 lock을 검증한 뒤 `train.execute()`를 그대로 호출하고, seed 표시만 바꿔 씁니다.
- **repeat_add 편집은 seed 1의 것을 그대로 썼습니다**(train `ff311551…`, 24,446건 복제, 같은 이벤트). 그래서 seed 1과의 차이는 모델 초기화·negative sampling·배치 순서 같은 학습 무작위성만 반영합니다. 편집도 seed마다 다시 뽑는 다른 세션의 추가 seed(예: D의 확장)와는 설계가 달라 두 분산을 직접 비교하면 안 됩니다.
- 이 결과는 18개 감사(`audit_results.py`)가 읽는 `session_*` 폴더가 아니라 `extension_H_seed2/`에 있습니다.
- 파일의 seed는 모두 2입니다(매니페스트, `resolved_config`, 지표 CSV의 seed 열). 다만 러너가 끝날 때 찍는 `COMPLETED … seed=1`은 L 실행기가 메모리 안의 값을 그대로 출력하는 표시 문제이고, 기록된 파일은 2입니다.

## 결과 (seed 1과 seed 2)

전체 지표는 [repeat_add-SASRec-s2.metrics.csv](repeat_add-SASRec-s2.metrics.csv)(57행), 실행 정보는 [repeat_add-SASRec-s2.manifest.json](repeat_add-SASRec-s2.manifest.json)에 있습니다.

| | seed 1 | seed 2 |
|---|---:|---:|
| 최적 epoch (valid GAUC) | 30 (0.59120) | 85 (0.59175) |
| 조기 종료 epoch | 55 | 110 |
| 학습 시간 | 약 7시간 | 약 15시간 |

**이벤트 반응 예측**

| 평가 소스 | 지표 | seed 1 | seed 2 | 지원 이벤트 / 사용자 |
|---|---|---:|---:|---|
| standard_valid | pooled AUC | 0.6082 | 0.6111 | 81,957 / 64,141 |
| standard_test | pooled AUC | 0.5981 | 0.6022 | 270,957 / 257,169 |
| standard_test | GAUC | 0.5799 | 0.5821 | |
| standard_test | macro AUC | 0.5813 | 0.5839 | |
| random_test | pooled AUC | 0.5983 | 0.6011 | 1,001,763 / 935,934 |
| random_test | GAUC | 0.6274 | 0.6263 | |
| random_test | macro AUC | 0.6280 | 0.6268 | |

**노출 후보 안 순위** (unique 노출 후보, any-positive. 전체 상품 검색 성능이 아님)

| 평가 소스 | 지표 | seed 1 | seed 2 |
|---|---|---:|---:|
| standard_test | NDCG@10 / @20 / @50 | 0.735 / 0.784 / 0.801 | 0.737 / 0.785 / 0.802 |
| random_test | NDCG@10 / @20 / @50 | 0.481 / 0.542 / 0.596 | 0.482 / 0.542 / 0.597 |

**전체 vocabulary top-50 추천의 인기 집중도**

| 지표 | K | seed 1 | seed 2 |
|---|---:|---:|---:|
| ARP | 10 / 50 | 831.9 / 669.7 | 794.8 / 673.8 |
| Gini | 10 / 50 | 0.916 / 0.884 | 0.902 / 0.876 |
| Coverage | 10 / 50 | 0.585 / 0.741 | 0.665 / 0.823 |
| APLT | 10 / 50 | 0.099 / 0.127 | 0.116 / 0.134 |

## 읽을 때 주의

- **seed 2개의 비교이므로 분산이나 유의성을 말할 수 없습니다.** AUC 계열은 두 seed가 소수점 둘째 자리 안쪽으로 비슷하지만, 같은 모델이라도 최적 epoch(30 대 85)와 학습 시간이 크게 달랐습니다. 같은 지표의 seed 사이 차이는 최소 두 개 이상의 seed가 쌓인 뒤에 봐야 합니다.
- **인기 집중도(Coverage, APLT)는 seed 사이 차이가 상대적으로 큽니다.** 이 값만으로 정확도나 선호 예측의 개선·악화를 말하지 않습니다.
- standard_test와 random_test는 사용자·시점·시나리오가 달라 한 숫자로 합치지 않았고, 차이를 인과 효과로 읽지 않습니다.
- seed 1 README의 "해석상 한계"(연속 복제가 쉬운 다음 아이템 예측을 만들고 이력 창을 줄임)가 이 결과에도 그대로 적용됩니다. 편집이 같으므로 그 효과의 크기도 같습니다.
- 가중치(`best.pth`)와 점수 원본은 이 컨테이너의 runtime에만 있고 `not_uploaded`입니다.

## 실행 이력

| 시도 | 기간 (UTC) | 결과 |
|---|---|---|
| 1 | 2026-11-18 12:32 ~ 2026-11-19 00:43 | 컨테이너 재시작으로 epoch 96에서 중단(최고 valid GAUC 0.59175 @ epoch 85, [attempt1 epoch 표](repeat_add-SASRec-s2.attempt1-container-restarted.epochs.csv)) |
| 2 | 2026-11-19 00:46 ~ 15:51 | 완료. 위 결과가 이 시도의 것 |

- 학습 도중 재개는 없어서 끊긴 시도는 처음부터 다시 했고, 두 시도의 검증 점수와 loss는 소수점까지 같아서 이 run은 재현됩니다.
- 실행 환경: `.venv-pure`(torch 2.15.0+cpu), jemalloc(`environment.json`에 기록).
