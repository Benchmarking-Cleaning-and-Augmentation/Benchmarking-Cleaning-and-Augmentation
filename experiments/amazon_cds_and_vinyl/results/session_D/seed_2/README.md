# CDS & Vinyl · session_D · repeat_add · seed 2

수집 시각(UTC): 2026-11-27T07:51:14.427127+00:00

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 | 최적 epoch (0-based) | 검증 NDCG@20 | 소요 시간 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BPR | completed | 0.05679873421808906 | 0.025554438971407634 | 90.82947988310892 | 0.1733850786270141 | 0.01637420566146736 | 0.8462980270748537 | 0.7753608593487747 | 179 | 0.0351 | 8.88 h |
| LightGCN | completed | 0.07290354871000032 | 0.032871162910749666 | 99.15507200749136 | 0.11524790919952209 | 0.019948729058347776 | 0.8800715243915946 | 0.664876356719257 | 219 | 0.0444 | 69.80 h |

train 1,305,012행, 요청·실제 편집 65,251건, 편집 후 1,370,263행. seed별 윤지 src/intervene.py --method repeat_add --budget_frac 0.05 사용. 편집·학습 seed를 함께 변경했습니다. 동일 seed의 두 백본은 편집 파일을 공유합니다. 원본 valid/test/item_stats/meta는 그대로 사용합니다.

CPU·최대300 epochs·eval_step5·stopping_step4·검증 NDCG@20·train_batch2048·eval_batch4096·topk50·최종ks10/20/50을 유지합니다. 첨부 CoSeRec의 고정 run_backbone.py/evaluate.py/YAML은 변경하지 않습니다. 별도 backbone_with_recovery.py가 원본 runner에 위임하고 epoch 경계에서 모델·optimizer·조기종료·RNG·가능한 loader generator 상태를 추가 저장합니다. 최신 복구 가중치와 Top-50에 실제 사용한 최적 가중치를 구분합니다.

metrics.csv는 완료 백본의 K10/20/50 전체 원본 수치 문자열을 보존합니다. weights.json은 backbone/checkpoint/bytes/sha256/local_path 다섯 키의 JSON 배열입니다. 실제 최적 .pth와 topk.csv.gz는 /workspace/downloads/에서 별도 보존하며 downloads.json 참조. gzip -dc <파일>.csv.gz > topk.csv 로 복원합니다. 용량 제한은 아직 발생하지 않아 분할하지 않았습니다.

미완료 백본은 최종 테스트 CSV·최종 Top-50·최종 가중치 목록이 아직 없습니다. 완료·실패·중단 상태와 시도별 내역은 training-status.json 및 logs에 기록합니다. 완료된 백본의 위 표에는 최종 값만 표시합니다.

## 검증된 Release 다운로드

- [CDS_repeat_add_D_BPR_s2_best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-repeat-add-session-D-seeds-2-3/CDS_repeat_add_D_BPR_s2_best.pth) · SHA-256 `7e2752cd2ecd430d3b6a779a43e3652e14fb7a3d9324f674cd8954ab1e4ffe39`
- [CDS_repeat_add_D_BPR_s2_topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-repeat-add-session-D-seeds-2-3/CDS_repeat_add_D_BPR_s2_topk.csv.gz) · SHA-256 `fae8e873ffa19362e0a4c9509c6e250f4b7219b3426db2d2c420ed12959c021d`
- [CDS_repeat_add_D_LightGCN_s2_best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-repeat-add-session-D-seeds-2-3/CDS_repeat_add_D_LightGCN_s2_best.pth) · SHA-256 `3811f13b3cc520fc542f540645f6d664ad009e45aeb966ab64215d31cdda7da4`
- [CDS_repeat_add_D_LightGCN_s2_topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-repeat-add-session-D-seeds-2-3/CDS_repeat_add_D_LightGCN_s2_topk.csv.gz) · SHA-256 `0c4a6d27388b0568b36631cf5c8ef716d5c439591aa20eda6c873f83290f7439`
