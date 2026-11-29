# Amazon Video Games · HSD × BPR · seeds 1, 2, 3

세 BPR 학습 seed 모두 학습·Top-50 생성·최종 K=10/20/50 평가에 성공했습니다. 부분 완료나 진행 중인 seed를 평균에 넣지 않았습니다.

| Backbone | Metric @20 | Mean ± sample std (ddof=1) | n_seeds |
|---|---|---:|---:|
| BPR | recall | 0.0692577193 ± 0.0014469591 | 3 |
| BPR | ndcg | 0.0302795694 ± 0.00056123971 | 3 |
| BPR | arp | 340.992642 ± 22.8696441 | 3 |
| BPR | aplt | 0.100278065 ± 0.00625048719 | 3 |
| BPR | tail_recall | 0.0116523179 ± 0.000595116217 | 3 |
| BPR | tail_recall_support | 34614 ± 0 | 3 |
| BPR | gini | 0.898862718 ± 0.00906074763 | 3 |
| BPR | coverage | 0.799573117 ± 0.0223428469 | 3 |

## Seed별 원본 결과

- [Backbone seed 1](seed_1/) · [metrics](seed_1/metrics.csv) · [Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-amazon_video_games-bpr-s1)
- [Backbone seed 2](seed_2/) · [metrics](seed_2/metrics.csv) · [Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-amazon_video_games-bpr-s2)
- [Backbone seed 3](seed_3/) · [metrics](seed_3/metrics.csv) · [Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-amazon_video_games-bpr-s3)

`metrics_by_seed.csv`는 기존 최종 CSV 지표의 문자열 정밀도를 보존합니다. **`seed`는 원래 HSD 정제 seed=1이고, 학습 seed는 `backbone_seed=1,2,3`입니다.** `metrics_summary.csv`는 K=10·20·50 전체 지표의 평균, 표본 표준편차(ddof=1), n_seeds=3을 A–L과 같은 long 형식으로 기록합니다.

## 비교 가능성과 해석

원본 입력 분할·item_stats, 편집 train, 학습·평가 설정, CPU device, export Top-50, 최종 평가 코드가 동일합니다. HSD 정제는 seed 1의 첨부 결과를 재사용했고 BPR 학습 seed만 바꿨습니다. 편집 train SHA-256은 세 seed 모두 `4b4af59271a24bf022478c2796f118d02bd3b2ff5a4b2f81e8d77cfc68fdb7c6`입니다. 따라서 이 평균±표준편차는 **고정된 HSD 정제 결과에서 BPR 학습 seed가 달라질 때의 변동**이며 HSD 정제 seed 자체의 변동은 포함하지 않습니다.

요청 삭제율 5%; 실제 삭제 31,253건(4.999984001587043%), train 625,062→593,809행. 공통 설정은 CPU, embedding64, lr0.001, batch2048, eval_batch_size6556928(사용자 승인), epochs300, stopping_step10, valid NDCG@20, Top-50, final ks10/20/50입니다. 최적 epoch와 실행 시간은 seed별로 다릅니다. 설정 비교는 `comparability.json`에 있습니다.

HSD 정제 모델 가중치는 제공되지 않았습니다. 세 Release의 `.pth`는 정제 후 추천 백본 BPR의 최적 가중치이며, 로그에서 실제 Top-50 내보내기에 사용한 파일만 포함합니다. seed 1의 중단된 checkpoint는 제외했습니다.

이 채팅에서 검증 가능한 범위는 Amazon Video Games × BPR 세 seed뿐입니다. ML-1M, CDS & Vinyl 및 다른 백본의 완료/진행 여부와 외부 실행 프로세스는 이 채팅에 증거가 없어 **미확인**입니다. 해당 조건을 완료했다고 표시하거나 재학습하지 않았습니다. 데이터·실행 설정이 A–L의 CDS & Vinyl 실험과 동일하다는 의미도 아닙니다. A–L은 결과 보관 형식만 참고했습니다.
