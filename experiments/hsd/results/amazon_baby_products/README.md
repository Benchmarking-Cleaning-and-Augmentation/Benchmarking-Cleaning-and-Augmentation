# Amazon Baby Products — HSD 실험 결과

Amazon Baby Products 데이터셋의 HSD 기반 데이터 정제 실험 결과이다. 전체 학습 interaction의 약 5%를 제거한 뒤 BPR, LightGCN, SASRec을 각각 세 개의 seed로 학습하였다.

## 1. 실험 설정

| 항목 | 설정 |
|---|---|
| 정제 방법 | HSD (interaction removal) |
| HSD variant | `official_hsd_fixed_budget_v1` |
| HSD seed | 1 (고정) |
| HSD sub-model | GRU4Rec |
| HSD 학습 epoch | 8 |
| HSD batch size | 256 |
| HSD 최대 시퀀스 길이 | 50 |
| HSD 실행 장치 | CPU |
| PyTorch 버전 | `2.8.0+cu128` |
| 정제 전 학습 interaction 수 | 939,529 |
| HSD가 탐지한 interaction 수 | 257,188 |
| 제거 요청 및 실제 제거 수 | 46,976 (약 5%) |
| 정제 후 학습 interaction 수 | 892,553 |
| Backbone | BPR, LightGCN, SASRec |
| Backbone seed | 1, 2, 3 |
| Backbone 최대 학습 epoch | 300 |

HSD upstream commit: `9c146a0829bdde98fcca7b3076fef40a00690580`

HSD manifest에 기록된 학습 데이터 SHA-256: `c244b5533e99e2f7affee4855fec64a04ae4289ad768a95a968ece23b7e58495`

## 2. 실험 반복 조건

HSD 정제 seed를 1로 고정하고, 동일하게 정제된 학습 데이터를 사용하는 조건에서 backbone 학습 seed만 1, 2, 3으로 변경하는 실험으로 설계하였다. 원본 CSV의 9개 실험에서 HSD seed와 정제 전후 interaction 수가 동일함을 확인하였다.

따라서 아래 표준편차는 HSD 정제 seed에 따른 변동성이 아니라 **HSD seed 1을 고정한 상태에서 backbone 학습 seed에 따른 성능 변동성**을 나타낸다.

## 3. 실험 결과 (K = 20)

각 backbone의 세 학습 seed에 대한 평균 ± 표본 표준편차(ddof=1)이다. 모든 지표는 원본 값 기준이며 백분율로 변환하지 않았다.

| 지표 @20 | BPR | LightGCN | SASRec |
|---|---:|---:|---:|
| Recall | 0.031791 ± 0.000344 | 0.034004 ± 0.000829 | 0.058546 ± 0.000897 |
| NDCG | 0.012732 ± 0.000172 | 0.014338 ± 0.000297 | 0.025886 ± 0.000527 |
| ARP | 1221.74 ± 111.51 | 744.50 ± 48.77 | 816.73 ± 15.77 |
| APLT | 0.014161 ± 0.002373 | 0.012329 ± 0.002133 | 0.039685 ± 0.007809 |
| Tail Recall | 0.000646 ± 0.000059 | 0.001202 ± 0.000198 | 0.004912 ± 0.001314 |
| Gini | 0.992913 ± 0.003413 | 0.979328 ± 0.004105 | 0.980528 ± 0.005450 |
| Coverage | 0.308629 ± 0.074705 | 0.363498 ± 0.040157 | 0.353687 ± 0.093291 |

각 실험에서 평가 순위가 생성된 사용자와 ground truth가 존재하는 사용자는 각각 150,777명이다. Tail Recall support는 K=10, 20, 50에서 모두 44,924이다.

K=10, 20, 50의 seed별 원본 결과는 `results/amazon_baby_products_hsd_backbones.csv`에서 확인할 수 있다. 위 요약표는 해당 원본 CSV의 반올림 전 수치로 계산하였다. 별도의 집계 CSV는 추가하지 않는다.

## 4. 실험 결과 폴더 구성

```text
experiments/hsd/results/amazon_baby_products/
├── README.md
├── BPR_seed1/
├── BPR_seed2/
├── BPR_seed3/
├── LightGCN_seed1/
├── LightGCN_seed2/
├── LightGCN_seed3/
├── SASRec_seed1/
├── SASRec_seed2/
└── SASRec_seed3/
```

각 seed별 실험 결과 폴더는 기존 구조를 유지한다.

## 5. 검증 범위 및 참고 사항

- 원본 CSV의 9개 backbone/seed 조합과 실험 설정을 확인하였으며, 첨부된 HSD 정제 manifest 및 LightGCN seed 1 manifest에서 공통 정제 설정과 기록된 학습 데이터 SHA-256이 일치함을 확인하였다.
- LightGCN seed 1 manifest에는 embedding size 64, learning rate 0.001, top-K export 50, best epoch 51, validation NDCG@20 0.0193, 중복 학습 interaction pair 0개가 기록되어 있다. 다른 실험에도 동일한 세부 설정이 적용되었는지는 별도 확인이 필요하다.
- 나머지 8개 run manifest의 학습 데이터 hash, 실제 정제 데이터의 hash, upstream 코드, 평가 masking 조건(Original mask/Edited mask), 그리고 현재 GitHub 파일 구성은 독립적으로 검증하지 않았다.
- 위 수치는 정제 후 절대 성능이며 baseline 대비 변화량이나 통계적 유의성을 나타내지 않는다. 보고서에 반영할 때는 평가 masking 조건이 다른 결과와 일치하는지 확인해야 한다.
