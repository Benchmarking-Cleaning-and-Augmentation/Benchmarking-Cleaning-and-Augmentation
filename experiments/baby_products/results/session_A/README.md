# Session A · Baby Products baseline 최종 결과

담당 baseline BPR·LightGCN의 학습, 최적 체크포인트 복원, 사용자 150,777명의 top-50 추천 생성과 K=10/20/50 평가가 모두 성공했습니다. baseline SASRec은 작업 L로 이전했고 이 세션에서 실행하지 않았습니다.

## 테스트 지표 @20

| 백본 | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | 0.030038 | 0.012039 | 998.238012 | 0.023977 | 0.980066 | 0.515120 | 0.000890 |
| LightGCN | 0.034349 | 0.014602 | 776.994495 | 0.012462 | 0.981977 | 0.355288 | 0.001158 |

전체 정밀도와 K=10/20/50 결과는 [metrics.csv](metrics.csv)에 있습니다. 검증 성능과 위 테스트 성능은 서로 다른 값입니다.

| 백본 | 학습한 epoch 수 | 최적 epoch (0부터 시작) | 최적 valid NDCG@20 | 전체 소요 |
|---|---:|---:|---:|---|
| BPR | 55 | 29 | 0.0148 | 약 34분 |
| LightGCN | 75 | 49 | 0.0194 | 약 6시간 15분 |

BPR 평가 완료는 2026-11-14 17:00경, LightGCN은 2026-11-14 23:15경(한국시간)입니다. 소요 시간에는 데이터 로딩·학습·검증·추천 생성·평가가 포함됩니다.

## 데이터·학습 조건과 출처

- Amazon Reviews 2023 `Baby_Products`, 공식 5-core leave-last-out 분할.
- 사용자 150,777명, 상품 36,013개, train 939,529 / valid 150,777 / test 150,777건.
- baseline은 train을 편집하지 않아 실제 편집 수는 0입니다. manifest의 budget_requested=46,976은 공통 요청 예산이며 baseline 편집을 뜻하지 않습니다.
- seed 1, 임베딩 64, learning rate 0.001, train batch 2048, eval batch 4096, 최대 300 epochs, eval_step=5, stopping_step=4.
- valid NDCG@20으로 최적 모델을 선택하고, 전체 상품을 대상으로 평가했습니다. 인기도/head·tail은 편집 전 train 기준으로 고정했습니다.
- CPU 4코어 한도, 메모리 32GiB, Python 3.12.14, PyTorch 2.15.0+cpu, RecBole 1.2.1. GPU는 사용하지 않았습니다.
- 실제 학습 소스는 `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 동결된 코드입니다. 이후 원격 CoSeRec 구현 변경은 이미 완료된 baseline 결과에 반영되지 않습니다.
- [manifests/](manifests/), [logs/](logs/), [training-status.json](training-status.json), [data-meta.json](data-meta.json), [data-sha256.json](data-sha256.json)에 조건·실행 상태·분할 식별 정보를 보존했습니다.

## 가중치 보관

가중치 두 파일 합계는 334,750,414 bytes(약 319MiB)입니다. 각 파일이 GitHub 일반 Git 파일 제한 100MiB를 초과하므로 바이너리는 이 커밋에 포함하지 않았습니다. [weights.json](weights.json)에 파일명·크기·SHA-256과 현재 머신의 로컬 경로를 기록했습니다.

현재 머신에는 모델별 외부 보관용 패키지를 다음 경로에 준비했습니다. 파일 이름은 세션 문자 대신 기법-모델 기준입니다.

```text
/workspace/artifacts/baseline-bpr.tar.gz
/workspace/artifacts/baseline-bpr.tar.gz.sha256
/workspace/artifacts/baseline-lightgcn.tar.gz
/workspace/artifacts/baseline-lightgcn.tar.gz.sha256
```

각 패키지는 해당 모델의 `.pth` 체크포인트 하나와 원래 train/valid/test·item_stats·meta, 실제 사용한 코드·config, 실행 패키지 버전, 평가 CSV·manifest·로그를 포함했습니다. 308MiB씩인 top-50 원본 CSV 두 개는 패키지에서 제외했으며 기존 run 디렉터리에는 남아 있습니다.

체크포인트는 학습 때의 ID 매핑을 재현할 수 있는 동일 데이터·코드와 함께 사용해야 합니다. `.pth`는 단순 weight tensor뿐 아니라 RecBole 설정·학습 상태도 포함하는 원래 체크포인트입니다. PyTorch 체크포인트는 신뢰할 수 있는 출처의 파일만 로드하세요.

**패키지는 현재 머신 로컬에만 존재하며 외부 클라우드 업로드/영구 보관은 아직 완료되지 않았습니다.** 연결 대상과 업로드 성공을 확인하기 전에는 백업됐다고 간주하지 않습니다. 머신 삭제 전에 목적지로 전달하고 업로드된 파일의 크기·체크섬을 확인해야 합니다.

기존 `baby-products-baseline-A.tar.gz`는 원본 보존용 이전 묶음이며 새 Release 업로드에는 사용하지 않습니다. 새 패키지의 내부 가중치도 `weights/baseline-bpr.pth`, `weights/baseline-lightgcn.pth`로 이름을 통일했습니다. 상세 규칙은 [WEIGHTS_HANDOFF.md](../../WEIGHTS_HANDOFF.md)를 따릅니다.
