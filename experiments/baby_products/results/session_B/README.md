# Session B · Baby Products random_drop 최종 결과

BPR·LightGCN 모두 학습, 최적 체크포인트 복원, 사용자 150,777명의 top-50 추천 생성, K=10/20/50 평가에 성공했습니다. 두 run 모두 exit 0입니다. SASRec은 작업 K로 이관했고 이 세션에서는 실행하지 않았습니다.

## 테스트 지표 @20

| 백본 | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | 0.031497 | 0.012512 | 1417.624846 | 0.012610 | 0.997071 | 0.189820 | 0.000356 |
| LightGCN | 0.034455 | 0.014361 | 763.662567 | 0.013249 | 0.981295 | 0.363008 | 0.001180 |

전체 정밀도와 K=10/20/50 지표는 [metrics.csv](metrics.csv)에 있습니다. 테스트 지표와 모델 선택에 쓴 검증 지표는 구분합니다.

| 백본 | 학습 epoch 수 | 최적 epoch (0부터 시작) | 최적 valid NDCG@20 | 평가 완료 (한국 시간) |
|---|---:|---:|---:|---|
| BPR | 35 | 9 | 0.0154 | 2026-11-14 17:44:52 |
| LightGCN | 75 | 49 | 0.019 | 2026-11-15 08:18:44 |

## 데이터와 재현 조건

- Amazon Reviews 2023 `Baby_Products` 공식 5-core leave-last-out 분할: 사용자 150,777명, 상품 36,013개, train 939,529 / valid 150,777 / test 150,777건.
- random_drop: seed 1, 예산 46,976건(5%)을 제거하여 편집 후 train 892,553건. 인기도는 원본 train 기준으로 고정.
- 최대 300 epochs, eval_step=5, stopping_step=4, valid NDCG@20 기준 최적 체크포인트, 전체 상품 대상 평가.
- 편집 코드: `yunji` 커밋 `2749d9c41892b3c949f1f69b6b93e79577bf6ec0`.
- 학습·평가 코드와 config: `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 동결된 사본.
- 큐 시작 커밋: `19d64558d54d456e1ef197abbc369e98c22c2f31`. B에서 SASRec을 제외할 때 기존 큐만 정지하고 LightGCN 프로세스는 유지했으며, 별도 감시 스크립트가 학습 성공 후 평가를 마쳤습니다.
- 환경: AMD EPYC 7763으로 표시되는 KVM 환경, CPU 할당 한도 4 vCPU 상당, 메모리 16GiB, GPU 없음. Python 3.12.14, PyTorch 2.15.0+cpu, RecBole 1.2.1. 전체 버전은 [environment.txt](environment.txt).
- 데이터와 편집 train의 SHA-256, 실제 manifest·출처, 상태 및 로그를 함께 보관했습니다.

## 가중치와 추천 원본

가중치와 top-50 원본 CSV는 로컬 run 디렉터리에 보존했습니다. 이 커밋에는 지표·로그·재현 기록만 포함하며, 가중치·데이터·추천 원본은 업로드하지 않았습니다. [weights.json](weights.json)에 체크포인트의 크기·SHA-256·로컬 경로를 기록했습니다. 다른 머신에서는 해당 로컬 경로로 파일에 접근할 수 없습니다.
