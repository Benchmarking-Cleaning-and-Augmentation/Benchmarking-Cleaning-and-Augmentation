# CDS & Vinyl · session C · random_add · seeds 1, 2, 3

BPR와 LightGCN의 세 seed 모두 학습·Top-50·최종 평가 성공을 검증했습니다. 부분 결과 평균은 포함하지 않습니다.

| 백본 | 지표 @20 | 평균 ± 표본 표준편차 (ddof=1) | seed 수 |
|---|---|---:|---:|
| BPR | recall | 0.05036219 ± 0.00041338696 | 3 |
| BPR | ndcg | 0.022236232 ± 0.00014425482 | 3 |
| BPR | arp | 89.533337 ± 10.024078 | 3 |
| BPR | aplt | 0.18854123 ± 0.022543641 | 3 |
| BPR | tail_recall | 0.012197911 ± 0.00105828 | 3 |
| BPR | tail_recall_support | 55392 ± 0 | 3 |
| BPR | gini | 0.82972302 ± 0.030090769 | 3 |
| BPR | coverage | 0.81248368 ± 0.043084399 | 3 |
| LightGCN | recall | 0.06498703 ± 0.00058303617 | 3 |
| LightGCN | ndcg | 0.029239534 ± 0.00026207011 | 3 |
| LightGCN | arp | 98.779149 ± 0.60593137 | 3 |
| LightGCN | aplt | 0.12518473 ± 0.00060473838 | 3 |
| LightGCN | tail_recall | 0.016410312 ± 0.00069522204 | 3 |
| LightGCN | tail_recall_support | 55392 ± 0 | 3 |
| LightGCN | gini | 0.87173309 ± 0.00070878906 | 3 |
| LightGCN | coverage | 0.70158144 ± 0.001825022 | 3 |

metrics_by_seed.csv는 원래 CSV 문자열 정밀도를 보존합니다. metrics_summary.csv는 K=10·20·50 전체 지표의 평균, 표본 표준편차와 n_seeds=3을 기록합니다.

seed별 README·상태·manifest·실제 로그·가중치/데이터 해시는 seed_1/, seed_2/, seed_3/에 보존합니다.

공통 조건: CPU, 해당 seed 편집/학습, random_add 5% 요청·적용 65,251건, train 1,305,012→1,370,263행, 원본 평가 분할·인기도 통계 유지. 최대 300 epochs, eval_step5, stopping_step4, valid NDCG@20 모델 선택, batch2048/4096, topk50, 최종 ks10/20/50.

재현 한계: seed 1 LightGCN은 epoch44 저장본에서 재개할 때 원본 RNG 진행 상태가 없어 seed1을 다시 초기화했습니다. 중단 없는 실행과 같은 샘플링 경로를 보장하지 않습니다. 이 이력과 원본 로그를 유지했습니다.

최적 가중치와 Top-50 gzip은 각 seed Release에 보관하며 weights.json의 checkpoint에 실제 검증한 URL을 기록합니다.
