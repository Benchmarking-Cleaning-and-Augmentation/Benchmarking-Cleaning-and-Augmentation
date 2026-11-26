# CDS & Vinyl · session B · random_drop · seeds 1,2,3

BPR·LightGCN 각각 seed1·2·3의 여섯 학습 및 최종 테스트 평가가 모두 성공한 뒤 작성했다. 백본별 서로 다른 seed 3개를 한 표본 집합으로 취급하며 표본 표준편차(ddof=1)를 계산했다. 미완료 seed나 검증 점수를 최종 테스트 통계에 넣지 않았다.

## 테스트 K=20 · 평균 ± 표본 표준편차

| 백본 | 지표 | 평균 ± 표준편차(ddof=1) | seed 수 |
|---|---|---:|---:|
| BPR | recall@20 | 0.05584886 ± 0.00024222251 | 3 |
| BPR | ndcg@20 | 0.024906625 ± 0.00012238467 | 3 |
| BPR | arp@20 | 91.368085 ± 3.8605805 | 3 |
| BPR | aplt@20 | 0.17026072 ± 0.0098129532 | 3 |
| BPR | tail_recall@20 | 0.015056326 ± 0.0010114598 | 3 |
| BPR | tail_recall_support@20 | 55392 ± 0 | 3 |
| BPR | gini@20 | 0.85030338 ± 0.014076666 | 3 |
| BPR | coverage@20 | 0.76106449 ± 0.024556247 | 3 |
| LightGCN | recall@20 | 0.06960186 ± 0.00079099012 | 3 |
| LightGCN | ndcg@20 | 0.031447746 ± 0.00029438284 | 3 |
| LightGCN | arp@20 | 97.701819 ± 1.6683648 | 3 |
| LightGCN | aplt@20 | 0.11687238 ± 0.0032122781 | 3 |
| LightGCN | tail_recall@20 | 0.018516513 ± 0.00064217801 | 3 |
| LightGCN | tail_recall_support@20 | 55392 ± 0 | 3 |
| LightGCN | gini@20 | 0.87876896 ± 0.003905751 | 3 |
| LightGCN | coverage@20 | 0.66717019 ± 0.010494237 | 3 |

metrics_by_seed.csv는 여섯 원본 최종 CSV의 모든 숫자 문자열과 K=10·20·50 지표를 보존한다. metrics_summary.csv는 각 백본·지표·K의 mean, std_ddof1, n_seeds를 기록한다. 원본 seed별 결과·README·가중치 Release 링크·manifest·로그·데이터 해시는 seed_1/, seed_2/, seed_3/에 보존한다.

CPU·최대300epochs·eval_step5·stopping_step4·원본분할·인기도·편집예산5%·배치2048/4096·검증NDCG20 모델선택·topk50·최종ks10/20/50을 유지했다. 각 seed로 편집을 한 번 생성해 두 백본이 공유했다. seed1 최초 체크포인트 재개 시 원본 RNG 부재로 seed1을 재초기화한 이력이 있고, 이후에는 RNG를 복원했다. 이 한계는 각 seed 문서에서 구분하며 중단 없는 동일 난수 경로라고 주장하지 않는다.
