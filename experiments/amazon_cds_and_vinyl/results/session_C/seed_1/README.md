# CDS & Vinyl · 담당 C · random_add · seed 1 · LightGCN

## 실행 상태 및 테스트 @20

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 | 최적 epoch (0-based) | 검증 NDCG@20 | 재개 구간 시간 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| LightGCN | completed | 0.06432239 | 0.02898148 | 98.18071539 | 0.12564217 | 0.01570624 | 0.87138486 | 0.70165604 | 209 | 0.0391 | 38.73시간 |

이 게시물은 seed 1 LightGCN 한 조건만 포함합니다. metrics.csv는 원래 최종 테스트 CSV를 바이트 그대로 복사해 K=10·20·50 전체 지표와 원래 정밀도를 보존합니다. epoch는 0 기준입니다.

## 실험 조건

- 윤지 첨부 src/intervene.py --method random_add --budget_frac 0.05 --seed 1. 요청/적용 추가 65,251건, 제거 0건.
- train 1,305,012 → 1,370,263행. valid/test 각 123,876행 및 원본 item_stats/meta 사용. 분할/인기도 재계산 없음.
- CPU, seed 1, 총 최대300 epochs, eval_step5, stopping_step4, valid NDCG@20 선택, topk50, 최종 ks10/20/50.
- 첨부 CoSeRec 공통 run_backbone.py/evaluate.py/백본 YAML. embedding64, n_layers2, lr0.001, train/eval/export batch2048/4096/512.
- 원본 공통 코드·YAML·데이터는 수정하지 않았습니다. 상태 복원·복구 저장·heartbeat는 별도 래퍼를 사용했습니다.
- 편집 train SHA-256: baeb6aaeff8e85cc6e3a4258e1bae7746a8dce5330c4185566a2260ee9d52b9c.
- 출처 커밋은 첨부 sources.json 선언값이며 ZIP에는 Git 메타데이터가 없어 Git 객체 수준 대조는 불가합니다. 소스 파일 해시는 verification/provenance.json에 있습니다.

## 완료·중단·재개 이력과 재현 한계

첫 시도는 epoch40 학습/39 검증 이후, 두 번째 시도는 epoch45 학습/44 검증 이후 중단됐으며 원인은 확정되지 않았습니다. 이전 로그도 seed 1입니다.
완료 시도는 두 번째 시도의 epoch44 저장본에서 모델·옵티마이저·조기종료 상태를 복원해 epoch45부터234까지 실행했습니다. 최적 epoch209를 복원해 Top-50과 최종 테스트를 생성했습니다.
이전 checkpoint에는 난수 진행 상태가 없어서 seed1 초기화로 이어갔으며, 중단 없는 실행과 동일한 샘플링 경로를 보장할 수 없습니다. 이 한계는 세 seed 집계에도 유지해야 합니다.
이후 복구용 latest.pth에는 RNG/loader generator를 저장했습니다. 최종 Top-50용 가중치는 best-resumed.pth이며 마지막 epoch234 복구 파일과 구분합니다.
완료 재개 구간은 38.73355시간(학습·추천·테스트 포함)입니다. 앞선 시도는 마지막 로그 기준 약8시간19분, 약9시간22분이며 중단의 정확한 시각을 몰라 총 학습시간은 확정할 수 없습니다.

## Release 가중치·Top-50

[GitHub Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/cds-random-add-session-C-seed-1)

- [CDS_random_add_C_seed1_LightGCN_best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-random-add-session-C-seed-1/CDS_random_add_C_seed1_LightGCN_best.pth) (218,374,985 bytes)
- [CDS_random_add_C_seed1_LightGCN_topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-random-add-session-C-seed-1/CDS_random_add_C_seed1_LightGCN_topk.csv.gz) (49,965,013 bytes)

GitHub Release API의 파일 크기와 SHA-256 digest가 로컬 원본과 일치합니다.

가중치 SHA-256: bf7a9bd381db40e02052f9271d810b9d46f432ad949fbbab286425d60b4f51b6. Top-50 원본 CSV SHA-256: 4a90b17ed0e75661bcd3a84f6a744d6f302e6912069bb02b391d6b243a46c424.
gzip 복원: `gzip -dc CDS_random_add_C_seed1_LightGCN_topk.csv.gz > topk.csv`.
대용량 가중치와 Top-50은 Git에 커밋하지 않고 Release에 첨부합니다. weights.json은 기존 session_D처럼 JSON 배열과 backbone/checkpoint/bytes/sha256/local_path 다섯 키를 사용하며, checkpoint에는 검증한 실제 다운로드 URL을 기록했습니다.

## 검증과 저장 위치

manifest의 seed/backbone_seed/run_name, 원본 테스트 CSV, 실제 로그의 --seed1 및 최적 가중치 복원, checkpoint 내부 seed/epoch/설정, 파일 SHA-256 및 gzip 해제 해시를 대조했습니다. verification/github-seed1-audit.json 참조.
요청한 seed1 LightGCN 산출물 누락은 없습니다. BPR 및 seed2/3 결과는 이번 첫 게시물에 포함하지 않습니다.
경로: yeji 브랜치 experiments/amazon_cds_and_vinyl/results/session_C/seed_1/.
별도 작업 폴더에서 복사본만 준비했으며 seed2/3 학습의 코드·데이터·출력 경로를 변경하지 않았습니다.
