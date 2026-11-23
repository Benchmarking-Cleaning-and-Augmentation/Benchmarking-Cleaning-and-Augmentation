# CDS & Vinyl · 담당 A · seed 1 · baseline

학습·평가는 BPR, LightGCN **2개 모두 완료**했다. 검증된 최종 산출물을 GitHub에 보관한다.

## 최종 테스트 @20

| 백본 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Gini@20 | Coverage@20 | Tail Recall@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | 0.05855856 | 0.02595134 | 96.72129024 | 0.16290080 | 0.86264688 | 0.74015889 | 0.01557987 |
| LightGCN | 0.07205593 | 0.03223135 | 99.07103918 | 0.11608907 | 0.87937005 | 0.66531274 | 0.01877527 |

metrics.csv에는 K=10·20·50 전체 지표를 원본 숫자 문자열로 보존한다. 표만 소수점 8자리로 표시한다.

## 최적 모델과 소요 시간

- BPR: 최적 epoch 134, 검증 NDCG@20 0.0354; 제어기 경과 시간 4시간 9분 41초.
- LightGCN: epoch 254에서 조기 종료, 최적 epoch 229, 검증 NDCG@20 0.0440; 최초 시작부터 완료까지 62시간 2분 32초(중단 대기 포함), 로그상 학습·검증 합 53시간 49분 41초.
- epoch는 RecBole 로그와 같은 0부터 시작하는 번호다. 최적 가중치 복원 로그·체크포인트 내부 seed/epoch/backbone/검증 점수·manifest·최종 CSV를 직접 대조했다. 검증 근거는 provenance/seed-verification.json에 있다.

## 실험 조건

- baseline × BPR·LightGCN, CPU 순차 실행, seed 1. train 1,305,012행; valid/test 각 123,876행. 원본 분할·인기도 통계 유지.
- baseline 요청/실제 편집 0/0건. 5% 비교 기준 예산은 65,251건이다. 윤지 src/intervene.py baseline으로 생성한 한 train을 두 백본이 공유하며 원본 train SHA-256과 일치한다.
- CoSeRec 공통 src/run_backbone.py, src/evaluate.py 및 원본 config/bpr.yaml, config/lightgcn.yaml. 최대300epochs, eval_step5, stopping_step4, 검증 NDCG@20 선택, topk50, 최종 ks10 20 50.
- 학습 배치2048, 평가 배치4096, export_batch512, CPU 스레드4. 실행 소스 해시·YAML·런타임 버전은 provenance/에 있다.
- sources.json의 CoSeRec 커밋 주장은 9cf11dda8828b9aabf1a92ebcd8284789b05da2e다. 소스 ZIP에 Git 이력이 없어 커밋을 독립 검증하지 못했다.
- LightGCN은 중단 후 epoch29 체크포인트에서 epoch30부터 재개했다. 최초 체크포인트에 RNG가 없어 seed1로 난수 상태를 재초기화했으므로 중단 없는 실행과 비트 단위 동일성을 보장하지 않는다. 이 결과는 해당 재개 이력을 포함한다.

## 가중치·추천과 Release

- [Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/amazon-cds-and-vinyl-session-A-seed1)
- [session-A-seed1-BPR-best-epoch134.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/amazon-cds-and-vinyl-session-A-seed1/session-A-seed1-BPR-best-epoch134.pth)
- [session-A-seed1-BPR-topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/amazon-cds-and-vinyl-session-A-seed1/session-A-seed1-BPR-topk.csv.gz)
- [session-A-seed1-LightGCN-best-epoch229.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/amazon-cds-and-vinyl-session-A-seed1/session-A-seed1-LightGCN-best-epoch229.pth)
- [session-A-seed1-LightGCN-topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/amazon-cds-and-vinyl-session-A-seed1/session-A-seed1-LightGCN-topk.csv.gz)

weights.json은 JSON 배열이며 backbone/checkpoint/bytes/sha256/local_path를 유지하고 실제 업로드 후 release_asset_url 및 topk_asset_url을 기록한다. URL은 실제 업로드된 Release 첨부파일의 GitHub 응답에서 기록했다.

각 .pth는 Top-50 생성에 실제 복원한 최적 가중치다. 모델당 123,876명×50개=6,193,800행의 추천을 원본 .csv와 gzip 압축본의 해시로 대조했다. 대용량 .pth 및 topk.csv.gz는 Git에 넣지 않고 Release 첨부로 제공한다. 원본 보관 경로는 weights.json에 있다.

## 파일

README.md, metrics.csv, manifests/, logs/, training-status.json, data-meta.json, data-sha256.json, edited-train-sha256.json, weights.json, provenance/. 모든 파일은 seed1 증거만 포함한다. seed2·3의 코드·데이터·출력·프로세스는 이 업로드 작업에서 변경하지 않았다.

누락: 학습 산출물 누락 없음. Release 링크와 실제 최적 가중치·추천 파일 해시를 위에서 확인할 수 있다.
