# CDS & Vinyl · session_D · repeat_add · seed 3

수집 시각(UTC): 2026-11-27T07:51:18.565531+00:00

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 | 최적 epoch (0-based) | 검증 NDCG@20 | 소요 시간 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BPR | completed | 0.058154929122671055 | 0.025978912344171216 | 86.87328215312085 | 0.17845627885950463 | 0.016753321779318313 | 0.8363824399229494 | 0.7830815709969788 | 234 | 0.0353 | 8.50 h |
| LightGCN | completed | 0.07203170912848332 | 0.032821759363454356 | 97.27237842681392 | 0.11755222964900386 | 0.01960571923743501 | 0.8770978748729996 | 0.6698780351348327 | 229 | 0.044 | 70.64 h |

train 1,305,012행, 요청·실제 편집 65,251건, 편집 후 1,370,263행. seed별 윤지 src/intervene.py --method repeat_add --budget_frac 0.05 사용. 편집·학습 seed를 함께 변경했습니다. 동일 seed의 두 백본은 편집 파일을 공유합니다. 원본 valid/test/item_stats/meta는 그대로 사용합니다.

CPU·최대300 epochs·eval_step5·stopping_step4·검증 NDCG@20·train_batch2048·eval_batch4096·topk50·최종ks10/20/50을 유지합니다. 첨부 CoSeRec의 고정 run_backbone.py/evaluate.py/YAML은 변경하지 않습니다. 별도 backbone_with_recovery.py가 원본 runner에 위임하고 epoch 경계에서 모델·optimizer·조기종료·RNG·가능한 loader generator 상태를 추가 저장합니다. 최신 복구 가중치와 Top-50에 실제 사용한 최적 가중치를 구분합니다.

metrics.csv는 완료 백본의 K10/20/50 전체 원본 수치 문자열을 보존합니다. weights.json은 backbone/checkpoint/bytes/sha256/local_path 다섯 키의 JSON 배열입니다. 실제 최적 .pth와 topk.csv.gz는 /workspace/downloads/에서 별도 보존하며 downloads.json 참조. gzip -dc <파일>.csv.gz > topk.csv 로 복원합니다. 용량 제한은 아직 발생하지 않아 분할하지 않았습니다.

미완료 백본은 최종 테스트 CSV·최종 Top-50·최종 가중치 목록이 아직 없습니다. 완료·실패·중단 상태와 시도별 내역은 training-status.json 및 logs에 기록합니다. 완료된 백본의 위 표에는 최종 값만 표시합니다.

## 검증된 Release 다운로드

- [CDS_repeat_add_D_BPR_s3_best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-repeat-add-session-D-seeds-2-3/CDS_repeat_add_D_BPR_s3_best.pth) · SHA-256 `2cd1beeb2ef476493a12a8b9186ce1957e98c41b03677e74a9e1f1bce00c6a6e`
- [CDS_repeat_add_D_BPR_s3_topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-repeat-add-session-D-seeds-2-3/CDS_repeat_add_D_BPR_s3_topk.csv.gz) · SHA-256 `cb99f52ff86e2e2d137e37dd3a9f69a53c1e19ef6a61342b44f6fddb28031cd0`
- [CDS_repeat_add_D_LightGCN_s3_best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-repeat-add-session-D-seeds-2-3/CDS_repeat_add_D_LightGCN_s3_best.pth) · SHA-256 `86531b8c7dfa51a1513babeafe23b55fe8f4002218831090abb3aacc3d5cf3fe`
- [CDS_repeat_add_D_LightGCN_s3_topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-repeat-add-session-D-seeds-2-3/CDS_repeat_add_D_LightGCN_s3_topk.csv.gz) · SHA-256 `7b05b58594112425949a67f70b11fdafd1f68f0d3731d6e26e75b6698de4b816`
