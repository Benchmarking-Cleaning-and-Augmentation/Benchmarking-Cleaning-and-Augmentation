# ML-1M × HSD × BPR — seed 1

학습·Top-50 생성·최종 테스트 평가 성공. HSD 정제 seed **1** 고정, BPR 학습 seed **1**. 원래 CSV 수치는 반올림 없이 metrics.csv에 보관했습니다.

## 테스트 @20

| 지표 | 값 |
|---|---:|
| recall@20 | 0.09544833547421021 |
| ndcg@20 | 0.07802311131571041 |
| arp@20 | 1156.107011589404 |
| aplt@20 | 0.12132450331125828 |
| tail_recall@20 | 0.019462522798634474 |
| tail_recall_support@20 | 5079.0 |
| gini@20 | 0.8565770885354467 |
| coverage@20 | 0.6141686182669789 |

## 학습 및 데이터

- 최적 epoch: **34 (0부터 시작; 35번째 epoch)**; 검증 NDCG@20 **0.093**.
- 실행한 epoch 수: 46; 최대 300, stopping_step=10.
- 실제 삭제: **39,986건 / 799,721건 = 4.999993747820%**; 요청 5%는 행 수로 반올림.
- train: **799,721 → 759,735건**; 원본에 없는 추가·변경 행 0건.
- 재사용 3.638906447초; 학습·검증·체크포인트 복원·추천 생성 합계 154.285753591초; 최종 평가 0.961244701초; 합계 **158.885904739초**.
- 학습과 추천 생성 시간은 원래 실행에서 따로 계측하지 않았으므로 분리 시간은 **미확인**. 설치·파일 준비·이후 검증 시간 제외. HSD 재학습 시간 제외.
- BPR, CPU, embedding_size=64, learning_rate=0.001, reg_weight=1e-5, train_batch_size=2048, eval_batch_size=4096.
- eval_step=1 (매 epoch 검증), validation NDCG@20, full-catalog ranking; 원본 benchmark_filename train/valid/test 고정 분할. 최종 테스트 K=10,20,50; Top-50, export_batch=512.
- OMP/MKL/OPENBLAS threads=1. 전체 실제 설정은 [training-config.json](training-config.json)의 체크포인트 내 Config를 참조.
- 입력 데이터 meta의 seed=0은 원래 분할 seed이며 BPR 학습 seed와 다릅니다. 원본 파일은 첨부 ZIP과 모두 바이트 단위로 일치합니다.

## HSD seed와 가중치 구분

`src/interventions/hsd.py --reuse_from /workspace/experiment/hsd_prepared_ml1m --budget_frac 0.05 --seed 1`로 별도 run에 저장했습니다. BPR seed 1·2·3이 **동일한 정제 데이터**를 공유합니다.

- 편집 train SHA-256: `9c722bbae08521ebf9644a76aea599a52f00b012d74b477875fff0e930db7bd8`.
- 원본 train SHA-256: `083b2f0007ee67d31bc5e617b805ccb2bf3d42b4f87884e3bbdd38f781e28fa8`.
- HSD variant: official_hsd_fixed_budget_v1, upstream `9c146a0829bdde98fcca7b3076fef40a00690580`.
- 첨부 manifest의 HSD 생성 설정: CPU, 8 epochs, batch=256, max_len=200, GRU4Rec. 이는 첨부 메타데이터이며 이 채팅에서 HSD를 다시 학습하지 않았습니다.
- **HSD 정제 모델 가중치: 미제공/미확인**. 첨부 ZIP에는 train_edited.csv와 manifest.json만 있습니다.
- **추천 백본 가중치: BPR 최적 검증 체크포인트**. [weights.json](weights.json)은 JSON 배열이며 파일 크기·해시·원래 로컬 경로를 기록합니다.

## 검증

체크포인트 Config seed, epoch, best_valid_score를 결과 행·manifest·복원 로그와 대조했습니다. 새 학습 없이 기존 체크포인트에서 재생성한 전체 **6,040명 × 50개 추천이 원본 Top-50과 정확히 일치**합니다. 최종 K=10·20·50 지표를 재계산해 원본 CSV와 허용오차 rel=1e-14, abs=1e-15 이내 일치함을 확인했습니다.

[checkpoint-verification.json](checkpoint-verification.json), [training-status.json](training-status.json), [data-sha256.json](data-sha256.json), [edited-train-sha256.json](edited-train-sha256.json)을 참조하세요. 원래 manifest와 CSV도 별도 보존했습니다. seed 1의 재사용 stdout은 별도 원본 로그가 없어 reuse-evidence.md로 증거와 한계를 기록했습니다.

## 코드 출처

사용자가 이 채팅에 첨부한 `Benchmarking-Cleaning-and-Augmentation-yeji-hsd (1).zip`. ZIP SHA-256 `e06f984562f09216cbd8b8d02eb6e7b1b2d8d1309290559244bf7267ba0676df`. 사용한 .py/.yaml은 ZIP과 일치합니다. **실행 당시 Git commit 및 현재 yeji와의 동일성은 미확인**. HSD upstream commit은 정제 모델 출처이며 벤치마크 코드의 Git commit이 아닙니다. 파일별 해시는 [code-provenance.json](code-provenance.json)에 있습니다.

## Release 업로드 상태

**Release 업로드 완료. 첨부파일 4개를 GitHub에서 다시 받아 원본 SHA-256과 모두 일치함을 확인했습니다.**
예정 태그: `hsd-ml1m-bpr-s1`. `.pth`, `topk.csv.gz`, `train_edited.csv.gz`, `reproduction-code-and-config.zip`을 별도 Release에 보관할 준비가 됐습니다. [release-assets.json](release-assets.json)에 준비 파일의 크기·SHA-256이 있습니다. 다운로드 URL과 검증 해시는 [downloads.json](downloads.json)과 [DOWNLOADS.md](DOWNLOADS.md)에 기록했습니다.

기존 session A–L의 README·가중치·해시·상태 파일 구조를 확인했습니다. 참고한 브랜치 커밋: `b473b6d560a6ea62e7663c5b63d0a4ad752084c7`. [../format-reference.json](../format-reference.json)에 형식 확인 근거를 기록했습니다.

### 검증된 Release 링크

[seed 1 Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-ml1m-bpr-s1)

- [BPR-Nov-17-2026_02-38-09.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-bpr-s1/BPR-Nov-17-2026_02-38-09.pth) · SHA-256 `749ab0f2f1b2931b537d5c5f671cc4e9f88f28eef0647548181ad497f7bb804a`
- [reproduction-code-and-config.zip](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-bpr-s1/reproduction-code-and-config.zip) · SHA-256 `0e3d91751b06d265411f7b9780d29de2aafc6d72e0ab1dd74621bd8fc33a3727`
- [topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-bpr-s1/topk.csv.gz) · SHA-256 `38043b08de8c0c818f82f989412f006b8a68eec900c3f0172bc3e1a459c81e9f`
- [train_edited.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-bpr-s1/train_edited.csv.gz) · SHA-256 `9cd59f4b210f92c6268d113fbdfa47deb117011dc1099891a9f6110cd9eb02b6`
