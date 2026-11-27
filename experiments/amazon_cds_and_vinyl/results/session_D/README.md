# CDS & Vinyl · 담당 D · repeat_add · seeds 1/2/3

seed_1/은 기존 완료 결과를 보존한 폴더이고, seed_2/·seed_3/은 같은 구조의 추가 실험입니다. 루트 metrics.csv는 완료 결과만 K=10·20·50 원래 정밀도로 합칩니다. weights.json은 같은 backbone이 seed마다 등장하며 local_path로 seed를 구분합니다. seed별 README·manifests·logs·해시·가중치 및 실제 다운로드 경로는 해당 하위 폴더를 참조하세요.

| seed | 백본 | 상태 | 테스트 NDCG@20 | 최적 epoch (0-based) | 검증 NDCG@20 |
|---|---|---|---|---|---|
| 1 | BPR | completed | 0.025626047884950796 | 154 | 0.0351 |
| 1 | LightGCN | completed | 0.03294571965654767 | 204 | 0.0447 |
| 2 | BPR | completed | 0.025554438971407634 | 179 | 0.0351 |
| 2 | LightGCN | completed | 0.032871162910749666 | 219 | 0.0444 |
| 3 | BPR | completed | 0.025978912344171216 | 234 | 0.0353 |
| 3 | LightGCN | completed | 0.032821759363454356 | 229 | 0.044 |

추가 조건: 신규 4건·재사용 0건. 원본 분할·통계·코드·예산·배치·검증은 유지하며 편집과 학습의 seed만 각각 2,3으로 변경합니다. 네 학습은 순차 실행합니다. 진행 중 결과는 최종 결과로 집계하지 않습니다. 중단 시 저장된 복구 체크포인트에서 이어가며 사건은 /workspace/repeat_add_D/additional_seeds/events.jsonl에 기록합니다. 루트 data-meta.json/data-sha256.json은 모든 seed가 공유하는 원본 입력 정보입니다.

<!-- seed-summary-start -->
## Seeds 1·2·3 최종 테스트 집계

세 seed의 BPR·LightGCN 모두 학습·추천·최종 평가 성공을 확인한 후 집계했습니다. 표본 표준편차는 ddof=1이며, 각 seed 결과의 원래 수치는 metrics_by_seed.csv에 보존합니다.

| 백본 | 지표 @20 | 평균 ± 표본 표준편차 | seed 수 |
|---|---|---|---|
| BPR | recall | 0.057511813 ± 0.00068079895 | 3 |
| BPR | ndcg | 0.0257198 ± 0.00022723659 | 3 |
| BPR | arp | 89.655337 ± 2.4190721 | 3 |
| BPR | aplt | 0.17302666 ± 0.0056174172 | 3 |
| BPR | tail_recall | 0.015952966 ± 0.0010747816 | 3 |
| BPR | tail_recall_support | 55392 ± 0 | 3 |
| BPR | gini | 0.84539407 ± 0.0085953721 | 3 |
| BPR | coverage | 0.77056059 ± 0.015489403 | 3 |
| LightGCN | recall | 0.072612936 ± 0.00050335682 | 3 |
| LightGCN | ndcg | 0.032879547 ± 6.2404024e-05 | 3 |
| LightGCN | arp | 98.757613 ± 1.3317564 | 3 |
| LightGCN | aplt | 0.1155653 ± 0.0018487863 | 3 |
| LightGCN | tail_recall | 0.019689967 ± 0.00022859402 | 3 |
| LightGCN | tail_recall_support | 55392 ± 0 | 3 |
| LightGCN | gini | 0.87993647 ± 0.0027735363 | 3 |
| LightGCN | coverage | 0.66258998 ± 0.0086606268 | 3 |

metrics_summary.csv에는 K=10·20·50 전체 지표와 n_seeds=3을 기록합니다.
<!-- seed-summary-end -->

추가 seed 최적 가중치·Top-50: [Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/cds-repeat-add-session-D-seeds-2-3). Seed 1은 기존 [Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/cds-repeat-add-session-D-seed-1)를 유지합니다.
