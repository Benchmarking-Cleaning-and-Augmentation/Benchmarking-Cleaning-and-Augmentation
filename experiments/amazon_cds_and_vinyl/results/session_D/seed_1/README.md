# CDS & Vinyl · 담당 D · repeat_add · seed 1

## 실행 상태 및 테스트 @20

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 | 최적 epoch (0-based) | 검증 NDCG@20 | 소요 시간 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BPR | completed | 0.05758178 | 0.02562605 | 91.26324833 | 0.16723861 | 0.01473137 | 0.85350173 | 0.75323934 | 154 | 0.0351 | 5.11시간 (학습·추천·평가) |
| LightGCN | completed | 0.07290355 | 0.03294572 | 99.84538813 | 0.11389575 | 0.01951545 | 0.88264001 | 0.65301555 | 204 | 0.0447 | 78.66시간 (학습·추천·평가) |

표는 표시용으로 반올림했습니다. `metrics.csv`는 완료된 백본의 K=10·20·50 전체 컬럼과 원본 CSV 수치 문자열을 그대로 모았습니다. epoch는 RecBole의 0-based 값입니다. 진행 중 검증값은 현재까지의 최적값이며 최종 테스트 결과가 아닙니다.

## 실험 조건

- 담당 D: repeat_add × BPR, LightGCN. 두 백본 순차 실행; 편집 파일 1개 공유. 신규 2건, 재사용 0건.
- 원본 train 1,305,012행; 요청 예산 5%=65,251건; 실제 추가 65,251건; 편집 후 1,370,263행; 제거 0건.
- 윤지 첨부 `src/intervene.py --method repeat_add --budget_frac 0.05 --seed 1` 사용.
- CPU, seed 1, 최대 300 epochs, eval_step=5, stopping_step=4, 검증 NDCG@20 기준 선택.
- 첨부 CoSeRec의 run_backbone.py/evaluate.py 및 백본 YAML 공통 사용; train_batch_size=2048, eval_batch_size=4096; topk=50; 최종 ks=10,20,50. 배치·분할·검증 축소 없음.
- valid/test/item_stats/meta는 원본 그대로이며 파일 해시 재검증 완료. 편집 train은 백본별 실제 사용 경로와 SHA-256을 기록.
- 소스 커밋은 첨부 sources.json의 선언값이며 ZIP에 Git 메타데이터가 없어 Git 객체 수준 대조는 불가. 소스 파일 해시는 provenance.json 참조.

## Release 가중치·Top-50

게시 완료: [seed 1 Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/cds-repeat-add-session-D-seed-1). GitHub에 저장된 네 자산 모두 로컬 파일과 크기 및 SHA-256 digest가 일치합니다. weights.json의 checkpoint 필드는 실제 최적 가중치 다운로드 URL입니다. 원본 파일명과 로컬 경로·크기·해시는 verification 및 downloads.json에 보존합니다.

- [BPR checkpoint](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-repeat-add-session-D-seed-1/CDS_repeat_add_D_BPR_best.pth) · 163,783,739 bytes
- [BPR topk_gzip](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-repeat-add-session-D-seed-1/CDS_repeat_add_D_BPR_topk.csv.gz) · 57,333,902 bytes
- [LightGCN checkpoint](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-repeat-add-session-D-seed-1/CDS_repeat_add_D_LightGCN_best.pth) · 218,375,763 bytes
- [LightGCN topk_gzip](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-repeat-add-session-D-seed-1/CDS_repeat_add_D_LightGCN_topk.csv.gz) · 57,439,555 bytes

압축본 복원: `gzip -dc <파일명>_topk.csv.gz > topk.csv`. 대용량 파일은 Git에 커밋하지 않고 Release 자산으로 게시합니다.

## 완료·중단 이력과 검증

두 백본 모두 seed 1 학습·Top-50 생성·최종 테스트 평가를 완료했습니다. BPR 최적 epoch 154, LightGCN 최적 epoch 204(0-based)입니다. LightGCN 앞선 시도는 epoch 23 후 중단됐고 원인 미확정이며, 완료 결과는 epoch 0부터 229까지 연속 실행한 2차 시도입니다. 앞선 시도는 완료 결과로 집계하지 않습니다. 표의 소요 시간은 완료 시도 기준입니다. logs의 이전 시도와 training-status.json으로 이력을 구분합니다.

manifest의 seed/backbone_seed/run_name, 원본 최종 테스트 CSV, 로그의 최적 모델 복원 기록, 실제 checkpoint 내부 seed/epoch/설정과 SHA-256, Top-50 gzip 복원 해시를 다시 대조했습니다. verification/github-seed1-audit.json 참조. 필요한 결과·로그·해시·가중치 누락은 없습니다.

## 저장 경로와 게시 상태

대상: `yeji` 브랜치의 `experiments/amazon_cds_and_vinyl/results/session_D/seed_1/`. 첨부 youngmin 프로토콜과 기존 session 형식에 맞췄습니다. 인증 복구 후 원격 youngmin 트리도 조회했으나 session_D 경로가 없어 해당 원격 폴더와의 직접 대조는 불가능했습니다. 이 폴더는 별도 업로드 작업 사본입니다. seed 2·3 학습 코드·데이터·출력 경로는 변경하지 않았습니다. Release 게시·자산 검증을 완료했습니다. 이 문서·지표·로그는 yeji 브랜치에 저장합니다.
