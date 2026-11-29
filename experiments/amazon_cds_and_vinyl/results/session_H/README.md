
<!-- H_THREE_SEED_SUMMARY_START -->
# CDS & Vinyl · Session H · repeat_add × SASRec

seed 1·2·3의 학습·최종 테스트 성공을 확인한 결과입니다. 각 seed의 문서·지표·manifest·로그·해시는 seed_1/·seed_2/·seed_3/에 보존합니다.

| 백본 | 지표 @20 | 평균 ± 표본 표준편차 | seed 수 |
|---|---|---|---|
| SASRec | recall@20 | 0.1351082265 ± 0.0001096010626 | 3 |
| SASRec | ndcg@20 | 0.07007392366 ± 0.0001637470579 | 3 |
| SASRec | arp@20 | 67.99436506 ± 1.132020458 | 3 |
| SASRec | aplt@20 | 0.3095972316 ± 0.005202890556 | 3 |
| SASRec | tail_recall@20 | 0.0644738109 ± 0.0008316866902 | 3 |
| SASRec | tail_recall_support@20 | 55392 ± 0 | 3 |
| SASRec | gini@20 | 0.7325379499 ± 0.00319407101 | 3 |
| SASRec | coverage@20 | 0.9428070568 ± 0.001766100629 | 3 |

표본 표준편차 ddof=1. metrics_by_seed.csv는 원본 문자열 정밀도를 유지하고, metrics_summary.csv는 K=10·20·50 전체 지표의 mean·std·seed_count·ddof를 기록합니다. seed 1은 중단 후 epoch 19에서 복원한 이력이 있으며 원래 체크포인트의 난수 상태 부재는 seed_1/README.md에 기록합니다.

<!-- H_THREE_SEED_SUMMARY_END -->
