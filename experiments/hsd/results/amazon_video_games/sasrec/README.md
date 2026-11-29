# Amazon Video Games · HSD × SASRec · seeds 1·2·3

**3개 seed 모두 학습·Top-50 생성·최종 테스트 K=10·20·50 성공을 확인했습니다.** 기존 결과와 체크포인트를 검증해 보관했으며 업로드 작업에서 새 모델을 학습하지 않았습니다.

| 백본 | 지표 @20 | 평균 ± 표본 표준편차 | n_seeds |
|---|---|---|---|
| SASRec | recall@20 | 0.141832520771 ± 0.000953511962018 | 3 |
| SASRec | ndcg@20 | 0.0668162224003 ± 0.00047972456371 | 3 |
| SASRec | arp@20 | 288.275091985 ± 4.03493443826 | 3 |
| SASRec | aplt@20 | 0.162690741014 ± 0.0167249994669 | 3 |
| SASRec | tail_recall@20 | 0.0409757131026 ± 0.00201844743283 | 3 |
| SASRec | tail_recall_support@20 | 34614 ± 0 | 3 |
| SASRec | gini@20 | 0.887915604767 ± 0.0195473107008 | 3 |
| SASRec | coverage@20 | 0.734941954292 ± 0.0944720529663 | 3 |


표본 표준편차 **ddof=1**, **n_seeds=3**. [metrics_by_seed.csv](metrics_by_seed.csv)는 원본 최종 테스트 지표 문자열을 유지하고 seed/hsd_seed/backbone_seed를 구분합니다. [metrics_summary.csv](metrics_summary.csv)는 K=10·20·50의 24개 지표별 mean·std·seed_count·n_seeds·ddof를 보관합니다.

- [seed 1 결과](seed_1/README.md) · [metrics.csv](seed_1/metrics.csv) · [Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-amazon_video_games-sasrec-s1)
- [seed 2 결과](seed_2/README.md) · [metrics.csv](seed_2/metrics.csv) · [Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-amazon_video_games-sasrec-s2)
- [seed 3 결과](seed_3/README.md) · [metrics.csv](seed_3/metrics.csv) · [Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-amazon_video_games-sasrec-s3)

## 비교 가능성

동일 원본 train/valid/test/item_stats 해시, 동일 HSD 정제 seed **1**의 편집 train, 동일 SASRec YAML·실제 모델/평가 설정을 사용했습니다. 백본 학습 seed만 1·2·3으로 달랐고 조기 종료 epoch와 최적 가중치는 각 seed 결과에 따릅니다. 평균·표준편차는 **고정 HSD seed 1 데이터에 대한 SASRec seed 1·2·3 변동**을 나타냅니다.

원본 train 625,062행 → 편집 train 593,809행, 실제 삭제 **31,253건** (요청 5%, 정수 반올림). 모든 seed의 편집 train SHA-256은 `4b4af59271a24bf022478c2796f118d02bd3b2ff5a4b2f81e8d77cfc68fdb7c6`입니다. 모든 최적 체크포인트로 전체 Top-50을 재생성해 원본과 byte-identical임을 확인했고, 24개 테스트 지표 문자열도 모두 재현됐습니다.

seed 1은 원래 CLI, seed 2·3은 난수/학습순서 저장 wrapper를 사용했습니다. wrapper의 수치적 동등성을 검증했고 seed 2는 저장된 38 epoch 상태에서 재개했습니다. 중단·폐기 작업과 전처리/추론의 시간 분리 한계는 각 seed README와 timing.json에 명시했습니다. [aggregation-status.json](aggregation-status.json)

## 범위와 미확인 사항

이 채팅에서 확인된 결과는 **Amazon Video Games × SASRec의 seed 1·2·3**입니다. 진행 중인 학습 프로세스는 없습니다. ML-1M, CDS & Vinyl 및 다른 백본 조건의 파일·프로세스는 이 채팅에서 확인되지 않아 업로드/집계하지 않았습니다. 사용자께서 알려주신 전체 진행 상황을 해당 조건의 실행 증거로 대체하지 않았습니다. [scope-and-limitations.json](scope-and-limitations.json)

HSD 정제 모델의 가중치는 첨부되지 않았습니다. 백본 SASRec 가중치는 각 seed Release에 보관합니다. 실행 코드의 역사적 Git commit은 미확인이며, 정확한 첨부 ZIP·코드 해시·실제 설정을 각 provenance와 reproduction.tar.gz에 보존했습니다. 다른 채팅에서 진행 중인 seed를 이 채팅에서 계속 감시하거나 재개할 수는 없습니다. 해당 채팅의 결과·manifest·로그·가중치를 같은 방식으로 검증한 뒤 해당 seed 폴더/Release를 추가해야 합니다.
