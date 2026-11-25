# CDS & Vinyl · session E · uniform_prune · seeds 1·2·3

모든 seed의 BPR·LightGCN 학습·Top-50 생성·최종 테스트 성공을 확인한 뒤 집계했다. 평균과 표본 표준편차(ddof=1), 각 백본 n=3. K=10·20·50 전체 지표는 CSV에 보관한다.

| 백본 | K=20 지표 | 평균 ± 표본 표준편차 | seed 수 |
|---|---|---:|---:|
| BPR | recall@20 | 0.0565457931 ± 0.0002074409234 | 3 |
| BPR | ndcg@20 | 0.02526138215 ± 0.0001720298049 | 3 |
| BPR | arp@20 | 88.97599844 ± 5.617152719 | 3 |
| BPR | aplt@20 | 0.1756919554 ± 0.006454216883 | 3 |
| BPR | tail_recall@20 | 0.01514057385 ± 0.0005766655285 | 3 |
| BPR | tail_recall_support@20 | 55392 ± 0 | 3 |
| BPR | gini@20 | 0.8422849491 ± 0.01148562846 | 3 |
| BPR | coverage@20 | 0.7742158069 ± 0.01292206247 | 3 |
| LightGCN | recall@20 | 0.07043871829 ± 0.0004028483298 | 3 |
| LightGCN | ndcg@20 | 0.03176552155 ± 0.0001429272304 | 3 |
| LightGCN | arp@20 | 98.75822153 ± 2.066995438 | 3 |
| LightGCN | aplt@20 | 0.1160577244 ± 0.001891792235 | 3 |
| LightGCN | tail_recall@20 | 0.01884146929 ± 0.0007020640193 | 3 |
| LightGCN | tail_recall_support@20 | 55392 ± 0 | 3 |
| LightGCN | gini@20 | 0.8805606081 ± 0.003584382357 | 3 |
| LightGCN | coverage@20 | 0.6629368543 ± 0.009788515118 | 3 |

각 seed 결과는 seed_1/, seed_2/, seed_3/에 보존한다. metrics_by_seed.csv는 원본 숫자 문자열을 유지하며 metrics_summary.csv에는 mean/std/n_seeds/ddof를 기록했다. seed 1 LightGCN은 중단 후 RNG 상태 없는 체크포인트에서 복구했으므로 중단 없는 실행과 완전히 동일한 난수 순서를 보장하지 않는다. 이 한계는 집계 결과에도 적용된다.
