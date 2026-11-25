# CDS & Vinyl — session_C / seed 3

정리 시각: 2026-11-26T07:24:38.106854+09:00 (Asia/Seoul).
담당: random_add × BPR, LightGCN. seed 1 결과는 기존 위치에 보존하며 이 폴더는 추가 seed 결과입니다.

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | completed | 0.0499289612192838 | 0.022238757375325095 | 80.15884190642255 | 0.20891375246213956 | 0.013214904679376083 | 0.802244137886962 | 0.848360747454403 |
| LightGCN | completed | 0.06522651683942006 | 0.029505447876792493 | 99.39230964835804 | 0.1254129129129129 | 0.016428365106874638 | 0.8712657747660202 | 0.7033680205885644 |

## 모델 선택과 시간

| 백본 | 최적 epoch (0 기준) | valid NDCG@20 | 실행 구간 시간 |
|---|---:|---:|---|
| BPR | 279 | 0.0306 | 23139.398초 |
| LightGCN | 214 | 0.0395 | 184515.238초 |

## 조건과 보관

CPU, seed 3, 최대 300 epochs, eval_step 5, stopping_step 4, valid NDCG@20 모델 선택, Top-50, 최종 K=10/20/50.
첨부 CoSeRec 공통 run_backbone.py·evaluate.py·백본 YAML을 변경 없이 사용합니다. 별도 래퍼는 복구용 저장/heartbeat만 추가하며 원래 학습 루프와 설정을 유지합니다.
train/eval/export batch 2048/4096/512, embedding_size64, learning_rate0.001; LightGCN n_layers2.
윤지 원본 intervene.py --method random_add --budget_frac 0.05 --seed 3. 요청/적용 65,251건, train 1,305,012 → 1,370,263행.
seed별 편집 train을 한 번 생성해 두 백본이 공유합니다. 원본 valid/test 각123,876행과 item_stats를 그대로 사용합니다.
편집 train SHA-256: 921d2a9f281723dee1e5fec13fb3e93905b49eb8594574b4f2af7d85a9be0a82.
metrics.csv는 완료된 백본의 K10/20/50 전체 지표만 원본 CSV 문자열 정밀도로 저장합니다.
weights.json은 backbone/checkpoint/bytes/sha256/local_path 키의 JSON 배열이며 실제 Top-50 생성에 사용한 최적 .pth만 포함합니다.
가중치·Top-50 CSV/gzip은 DOWNLOADS.md에 링크된 별도 파일입니다. 25MiB 분할본 및 복원 스크립트를 제공합니다.
복구용 recovery/latest.pth와 검증 최적 recovery/best.pth를 구분합니다. Python/NumPy/Torch RNG와 train/valid loader generator 상태를 첫 epoch부터 저장합니다.
최초 기동은 queue.py 이름이 표준 모듈과 충돌해 학습 시작 전에 종료됐으며 run_additional_seeds.py로 변경해 해결했습니다. 초기 오류와 재기동 이력은 로그/attempt_history에 보존합니다.
중단 알림 자동화 재활성화는 예약 작업 10개 한도로 거절됐습니다. 로컬 heartbeat/중단 기록은 유지하지만 외부 사용자 알림은 현재 비활성 상태입니다.
진행/중단/실패는 완료가 아닙니다. 미완료 백본의 테스트 CSV·Top50·완료 manifest·최종 가중치는 아직 없으며 weights.json/metrics.csv에 넣지 않습니다.
현재 작업공간에는 youngmin Git checkout이 없어 로컬 지정 경로에 정리하며 commit/push하지 않습니다.

## 가중치 보관 위치

- BPR: /workspace/cds_random_add_C/additional_seeds/runs/random_add-5pct-BPR-s3/recovery/best.pth (완료 전에는 중간 가중치).
- LightGCN: /workspace/cds_random_add_C/additional_seeds/runs/random_add-5pct-LightGCN-s3/recovery/best.pth (완료 전에는 중간 가중치).


## GitHub Release 보관

- [CDS_random_add_C_seed3_BPR_best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-random-add-session-C-seed-3/CDS_random_add_C_seed3_BPR_best.pth) · SHA-256 `59ab64c63f4712caa73756ce61375f6055d17cb485a2167fba5b3fae6eccc264`
- [CDS_random_add_C_seed3_BPR_topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-random-add-session-C-seed-3/CDS_random_add_C_seed3_BPR_topk.csv.gz) · SHA-256 `6d59190275e5376614814640f5e44c0a9082cdf1a3507046fbeef221ed5d4cb4`
- [CDS_random_add_C_seed3_LightGCN_best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-random-add-session-C-seed-3/CDS_random_add_C_seed3_LightGCN_best.pth) · SHA-256 `1458952aee82c0cf1e156bf44c49f69f2a060b0c0420701f40faaa9114b6cce8`
- [CDS_random_add_C_seed3_LightGCN_topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-random-add-session-C-seed-3/CDS_random_add_C_seed3_LightGCN_topk.csv.gz) · SHA-256 `27e144afb494a064b64a1818d66136c6e522cfb90f0c4c266edb10533b56c901`
