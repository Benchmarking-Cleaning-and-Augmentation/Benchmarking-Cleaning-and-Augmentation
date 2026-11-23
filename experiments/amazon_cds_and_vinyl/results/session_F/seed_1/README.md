# CDS & Vinyl · 담당 F · CoSeRec 삽입 전용 · seed 1

## 실행 상태 및 테스트 @20

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 | 최적 epoch (0-based) | 검증 NDCG@20 | 소요 시간 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BPR | completed | 0.05726694 | 0.02566755 | 93.63636298 | 0.17817576 | 0.01604925 | 0.84815348 | 0.78547611 | 139 | 0.0346 | 2.4775시간 (완료 실행) |
| LightGCN | completed | 0.06981982 | 0.03177181 | 94.60916602 | 0.12566316 | 0.01933492 | 0.86775757 | 0.71799261 | 254 | 0.0433 | 32.0650시간 (완료 실행) |

표만 표시용으로 반올림했습니다. metrics.csv는 완료된 두 백본의 K=10·20·50 전체 열과 원본 수치 문자열 정밀도를 유지합니다.

## 실험 조건

- CoSeRec insert only (`--sub_frac 0`) × BPR·LightGCN, CPU, 편집/학습 seed 1. 두 백본이 같은 편집 train을 공유합니다.
- 원본 train 1,305,012행; 요청/실제 삽입 65,251건, 삭제 0건; 편집 후 1,370,263행.
- 첨부 CoSeRec 고정 소스의 run_backbone.py/evaluate.py 및 config/bpr.yaml·lightgcn.yaml을 공통 사용했습니다. 선언 커밋은 sources.json의 9cf11dda8828b9aabf1a92ebcd8284789b05da2e이며 첨부 ZIP에 Git 이력이 없어 커밋 일치 자체는 독립 인증하지 못했습니다. 소스 파일 해시를 함께 보존합니다.
- 최대 300 epochs, eval_step=5, stopping_step=4, valid NDCG@20 모델 선택, topk=50, test ks=10/20/50. train/eval batch=2048/4096, export batch=512. 데이터·배치·검증 축소 없음.
- 기본 cooccurrence cosine, 이웃 20개, history_length 사용자 가중치, adjacent timestamp. valid/test/item_stats/meta는 원본 파일 해시로 재검증했습니다.

## Release 가중치·Top-50

[seed 1 Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/cds-coserec-insert-session-F-seed-1). weights.json의 checkpoint는 Top-50 생성에 실제 사용한 최적 가중치의 다운로드 URL입니다. 자산명·크기·SHA-256은 downloads.json과 verification에 기록합니다.

- [BPR checkpoint](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-coserec-insert-session-F-seed-1/CDS_coserec_insert_F_BPR_seed1_best.pth) · 163,783,675 bytes · SHA-256 `61248eb49bc075c6ebaffdf81a88b94bed48121c2d1f57acaf770ca16746a4f5`
- [BPR topk_gzip](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-coserec-insert-session-F-seed-1/CDS_coserec_insert_F_BPR_seed1_topk.csv.gz) · 57,361,905 bytes · SHA-256 `de4dfd2780100c6f7d54d04a6c50a4508824d1c8381f95e427cef23af7f9af9d`
- [LightGCN checkpoint](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-coserec-insert-session-F-seed-1/CDS_coserec_insert_F_LightGCN_seed1_best.pth) · 218,375,579 bytes · SHA-256 `67463b1fc37d2bf7cd9e154219c342243153353e54fe882d31f2d819f9fb6da4`
- [LightGCN topk_gzip](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-coserec-insert-session-F-seed-1/CDS_coserec_insert_F_LightGCN_seed1_topk.csv.gz) · 57,550,675 bytes · SHA-256 `2c14e55cbb46bca3f523680d2dc90b6169fd4fc29a8ef48591859f83e143b076`

복원: `gzip -dc <파일명>_topk.csv.gz > topk.csv`. 대용량 파일은 Git 커밋에서 제외하고 Release에만 게시합니다.

## 완료·중단 이력과 검증

두 백본 모두 학습·최적 가중치 복원·사용자 123,876명의 Top-50 생성·최종 테스트 평가에 성공했습니다. manifest와 CSV의 seed/backbone_seed, 로그의 seed 인수와 best checkpoint 복원 메시지, 실제 .pth 내부 seed/epoch/설정, gzip 복원 해시를 대조했습니다. 누락된 요청 산출물은 없습니다.

BPR 최적 epoch 139, LightGCN 최적 epoch 254입니다. LightGCN은 이전 두 시도 중단 후 가장 진전된 epoch 64 체크포인트에서 epoch 65부터 model/optimizer/조기종료 상태를 복원했습니다. 원본 체크포인트에 RNG 상태가 없어 중단 없이 실행한 결과와의 수치적 동일성을 주장하지 않습니다. seed 1 결과 비교 시 이 재개 이력을 고려해야 합니다.

LightGCN 표의 소요 시간은 재개부터 최종 평가까지 32시간 3분 54초입니다. 이전 두 시도를 포함한 실행 시간은 최소 48시간 1분 12초이며 중단 후 대기 시간은 제외합니다. 이전 시도 로그와 training-status.json을 보존했습니다.

## 저장 경로

`yeji` 브랜치의 `experiments/amazon_cds_and_vinyl/results/session_F/seed_1/`. 업로드는 별도 작업 사본에서 수행했으며 학습 프로세스가 사용하는 코드·데이터·출력 경로는 변경하지 않았습니다. 영민 프로토콜 및 기존 session_D/seed_1 구조를 따릅니다. 현재 youngmin 원격 트리에는 요청한 Baby Products session_D 경로가 없어 해당 폴더 자체와의 직접 대조는 불가능했습니다.
