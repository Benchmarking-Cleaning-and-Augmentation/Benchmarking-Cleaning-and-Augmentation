# KuaiRand-Pure · 세션 H 추가 seed 3 · repeat_add × SASRec (seed 1·2·3 비교)

**상태: 완료(`completed`) · 정식 pure-v1 18개 결과가 아닌 확장 실행.** 학습, 점수 생성, 평가가 모두 성공했습니다(`training_completed`, `evaluation_completed` true). seed 1은 [../session_H/](../session_H/README.md), seed 2는 [../extension_H_seed2/](../extension_H_seed2/README.md)에 그대로 있고 이 폴더는 건드리지 않았습니다. 이 폴더에는 seed 3의 파일과 세 seed 비교표([summary_seeds.csv](summary_seeds.csv))가 있습니다.

## 무엇을 바꿨나

- **훈련 seed만 3으로 바꿨습니다.** 같은 ready lock(`4e48c342…`), 같은 잠금 코드, 입력, config로 실행했고 잠금된 파일은 수정하지 않았습니다([extension_H/run_seed.py](../../extension_H/run_seed.py), seed 2와 같은 실행기).
- **repeat_add 편집은 세 seed 모두 seed 1의 것을 그대로 썼습니다**(train `ff311551…`, 24,446건 복제). 그래서 아래의 seed 사이 차이는 모델 초기화·negative sampling·배치 순서 같은 **학습 무작위성만** 반영합니다. 편집도 seed마다 다시 뽑는 다른 세션의 추가 seed와는 설계가 달라 분산을 직접 비교하면 안 됩니다.
- 이 결과는 18개 감사가 읽는 `session_*` 폴더가 아니라 `extension_H_seed3/`에 있고, 파일의 seed는 모두 3입니다(매니페스트, `resolved_config`, 지표 CSV의 seed 열). 러너가 끝날 때 찍는 `COMPLETED … seed=1`은 L 실행기의 메모리 값 출력 표시 문제입니다.

## 세 seed 비교

전체 지표는 [repeat_add-SASRec-s3.metrics.csv](repeat_add-SASRec-s3.metrics.csv)(57행)에 있습니다. 평균과 표준편차(n−1)는 [summary_seeds.csv](summary_seeds.csv)에 있습니다.

| | seed 1 | seed 2 | seed 3 |
|---|---:|---:|---:|
| 최적 epoch (valid GAUC) | 30 (0.59120) | 85 (0.59175) | 15 (0.59241) |
| 조기 종료 epoch | 55 | 110 | 40 |
| 학습 시간 | 약 7.0시간 | 약 15.0시간 | 약 5.6시간 |

**이벤트 반응 예측** (지원 이벤트 수는 세 seed가 같음: standard_valid 81,957 / standard_test 270,957 / random_test 1,001,763)

| 평가 소스 | 지표 | seed 1 | seed 2 | seed 3 | 평균 ± 표준편차 |
|---|---|---:|---:|---:|---:|
| standard_valid | pooled AUC | 0.6082 | 0.6111 | 0.6078 | 0.6090 ± 0.0018 |
| standard_valid | GAUC | 0.5912 | 0.5918 | 0.5924 | 0.5918 ± 0.0006 |
| standard_test | pooled AUC | 0.5981 | 0.6022 | 0.5975 | 0.5993 ± 0.0026 |
| standard_test | GAUC | 0.5799 | 0.5821 | 0.5813 | 0.5811 ± 0.0011 |
| standard_test | macro AUC | 0.5813 | 0.5839 | 0.5829 | 0.5827 ± 0.0013 |
| random_test | pooled AUC | 0.5983 | 0.6011 | 0.5974 | 0.5989 ± 0.0019 |
| random_test | GAUC | 0.6274 | 0.6263 | 0.6294 | 0.6277 ± 0.0015 |
| random_test | macro AUC | 0.6280 | 0.6268 | 0.6301 | 0.6283 ± 0.0017 |

**노출 후보 안 순위** (unique 노출 후보, any-positive. 전체 상품 검색 성능이 아님)

| 평가 소스 | 지표 | seed 1 | seed 2 | seed 3 |
|---|---|---:|---:|---:|
| standard_test | NDCG@20 | 0.7836 | 0.7846 | 0.7835 |
| random_test | NDCG@20 | 0.5415 | 0.5420 | 0.5424 |

**전체 vocabulary top-50 추천의 인기 집중도**

| 지표 | K | seed 1 | seed 2 | seed 3 | 평균 ± 표준편차 |
|---|---:|---:|---:|---:|---:|
| Coverage | 10 | 0.585 | 0.665 | 0.441 | 0.564 ± 0.114 |
| Coverage | 50 | 0.741 | 0.823 | 0.612 | 0.725 ± 0.106 |
| ARP | 10 | 831.9 | 794.8 | 862.3 | 829.7 ± 33.8 |
| Gini | 10 | 0.916 | 0.902 | 0.937 | 0.918 ± 0.018 |
| APLT | 10 | 0.099 | 0.116 | 0.074 | 0.097 ± 0.021 |

## 읽을 때 주의

- **AUC·NDCG 계열은 세 seed가 서로 가깝습니다**(예: random_test GAUC 0.6263~0.6294, standard_test GAUC 0.5799~0.5821). 표준편차는 대략 0.001~0.003 수준입니다. 그래도 seed가 3개라서 이 표준편차는 잡음의 대략적인 크기일 뿐 신뢰구간이 아니고, 유의성 검정도 하지 않았습니다.
- **인기 집중도(Coverage, APLT, Gini, ARP)는 seed 사이 차이가 큽니다.** Coverage@10은 0.441~0.665로 표준편차가 평균의 약 20%입니다. 같은 모델·편집에서도 이 정도 변동이 있으므로, 이 지표에서 기법 간 작은 차이를 읽을 때는 이 정도 흔들림을 기준으로 삼아야 합니다. 정확도 변화로 해석하지 않습니다.
- **최적 epoch와 학습 시간이 seed마다 크게 달랐습니다**(15, 30, 85). valid GAUC가 고점 뒤에 오르내리는 폭이 작아서 어느 epoch가 최적으로 뽑히는지가 seed에 민감합니다. 최종 테스트 점수에는 이 선택이 그대로 반영됩니다.
- 이 결과는 baseline과의 비교 없이 단독으로는 repeat_add의 효과를 말해 주지 않습니다. 같은 seed·같은 평가 소스끼리의 비교는 공통 감사에서 합니다. standard_test와 random_test는 사용자·시점·시나리오가 달라 한 숫자로 합치지 않았고 차이를 인과 효과로 읽지 않습니다.
- seed 1 README의 "해석상 한계"(연속 복제가 쉬운 다음 아이템 예측을 만들고 이력 창을 줄임)는 세 seed 모두에 같은 크기로 적용됩니다. 편집이 같기 때문입니다.
- 가중치(`best.pth`)와 점수 원본은 이 컨테이너의 runtime에만 있고 `not_uploaded`입니다.

## 실행 이력

- seed 3은 2026-11-19 15:52 ~ 21:30 UTC에 한 번에 완료됐고 중단은 없었습니다. 실행 환경은 `.venv-pure`(torch 2.15.0+cpu), jemalloc이며 `environment.json`에 기록돼 있습니다.
- 앞선 두 seed는 컨테이너 재시작으로 끊긴 시도가 있었고(seed 1 두 번, seed 2 한 번), 끊긴 시도의 epoch 표는 각 폴더에 보존돼 있습니다.
