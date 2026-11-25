# CDS & Vinyl — session_C / seed 2

정리 시각: 2026-11-26T07:24:34.728081+09:00 (Asia/Seoul).
담당: random_add × BPR, LightGCN. seed 1 결과는 기존 위치에 보존하며 이 폴더는 추가 seed 결과입니다.

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | completed | 0.05040524395363105 | 0.02209073134601279 | 100.10031805999547 | 0.16432157964416028 | 0.011102686308492201 | 0.8618781532347191 | 0.7646973257245161 |
| LightGCN | completed | 0.06541218637992832 | 0.02923166860519909 | 98.7644220833737 | 0.12449909587006362 | 0.01709633160023108 | 0.8725486371799183 | 0.6997202640707172 |

## 모델 선택과 시간

| 백본 | 최적 epoch (0 기준) | valid NDCG@20 | 실행 구간 시간 |
|---|---:|---:|---|
| BPR | 89 | 0.0298 | 7470.007초 |
| LightGCN | 204 | 0.0391 | 22276.592초 |

## 조건과 보관

CPU, seed 2, 최대 300 epochs, eval_step 5, stopping_step 4, valid NDCG@20 모델 선택, Top-50, 최종 K=10/20/50.
첨부 CoSeRec 공통 run_backbone.py·evaluate.py·백본 YAML을 변경 없이 사용합니다. 별도 래퍼는 복구용 저장/heartbeat만 추가하며 원래 학습 루프와 설정을 유지합니다.
train/eval/export batch 2048/4096/512, embedding_size64, learning_rate0.001; LightGCN n_layers2.
윤지 원본 intervene.py --method random_add --budget_frac 0.05 --seed 2. 요청/적용 65,251건, train 1,305,012 → 1,370,263행.
seed별 편집 train을 한 번 생성해 두 백본이 공유합니다. 원본 valid/test 각123,876행과 item_stats를 그대로 사용합니다.
편집 train SHA-256: 6cbb72cbc5af2d2b3672a11289176a7d35e8b9e37f66c99c05d3d2bcfb70e395.
metrics.csv는 완료된 백본의 K10/20/50 전체 지표만 원본 CSV 문자열 정밀도로 저장합니다.
weights.json은 backbone/checkpoint/bytes/sha256/local_path 키의 JSON 배열이며 실제 Top-50 생성에 사용한 최적 .pth만 포함합니다.
가중치·Top-50 CSV/gzip은 DOWNLOADS.md에 링크된 별도 파일입니다. 25MiB 분할본 및 복원 스크립트를 제공합니다.
복구용 recovery/latest.pth와 검증 최적 recovery/best.pth를 구분합니다. Python/NumPy/Torch RNG와 train/valid loader generator 상태를 첫 epoch부터 저장합니다.
최초 기동은 queue.py 이름이 표준 모듈과 충돌해 학습 시작 전에 종료됐으며 run_additional_seeds.py로 변경해 해결했습니다. 초기 오류와 재기동 이력은 로그/attempt_history에 보존합니다.
중단 알림 자동화 재활성화는 예약 작업 10개 한도로 거절됐습니다. 로컬 heartbeat/중단 기록은 유지하지만 외부 사용자 알림은 현재 비활성 상태입니다.
진행/중단/실패는 완료가 아닙니다. 미완료 백본의 테스트 CSV·Top50·완료 manifest·최종 가중치는 아직 없으며 weights.json/metrics.csv에 넣지 않습니다.
현재 작업공간에는 youngmin Git checkout이 없어 로컬 지정 경로에 정리하며 commit/push하지 않습니다.

## 가중치 보관 위치

- BPR: /workspace/cds_random_add_C/additional_seeds/runs/random_add-5pct-BPR-s2/recovery/best.pth (완료 전에는 중간 가중치).
- LightGCN: /workspace/cds_random_add_C/additional_seeds/runs/random_add-5pct-LightGCN-s2/recovery/best.pth (완료 전에는 중간 가중치).

## 중단·재개 이력

- LightGCN: 마지막 완료 epoch 78에서 중단 확인. 원인: Supervisor, worker, and local watchdog absent after environment became available. No exit code or traceback; exact cause unknown..
- LightGCN: 마지막 완료 epoch 78에서 중단 확인. 원인: No live supervisor/trainer/watchdog after environment startup; exact interruption cause unconfirmed..
- LightGCN: epoch 197 체크포인트에서 198부터 모델·옵티마이저·조기종료·난수 상태를 복원해 재개.


## GitHub Release 보관

- [CDS_random_add_C_seed2_BPR_best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-random-add-session-C-seed-2/CDS_random_add_C_seed2_BPR_best.pth) · SHA-256 `b3ca62e285cb5eb59fe8fce0ac48a369ae4deec4e644f63ff40de78ee71703c8`
- [CDS_random_add_C_seed2_BPR_topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-random-add-session-C-seed-2/CDS_random_add_C_seed2_BPR_topk.csv.gz) · SHA-256 `8413244a479559d4eb2bd16ce708cbee27f21457759e3d100a421f3fa445175a`
- [CDS_random_add_C_seed2_LightGCN_best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-random-add-session-C-seed-2/CDS_random_add_C_seed2_LightGCN_best.pth) · SHA-256 `396200b1207f2ac244cce0262770bafc29ac6f3f8dacc42a1343a40307711115`
- [CDS_random_add_C_seed2_LightGCN_topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-random-add-session-C-seed-2/CDS_random_add_C_seed2_LightGCN_topk.csv.gz) · SHA-256 `b1882ccf03165c9b7a98dc1be1530757ec21d7d4e0987ad411db16214f38a2a9`
