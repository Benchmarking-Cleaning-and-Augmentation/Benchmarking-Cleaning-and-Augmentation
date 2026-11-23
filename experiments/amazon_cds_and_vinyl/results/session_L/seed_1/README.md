# CDS & Vinyl — session_L / seed_1

- 담당 조건: **baseline × SASRec 1개**. 상태: **완료** (`completed`).
- 신규 조건 1건, 기존 완료 결과 재사용 0건. 재개 횟수: 4회.
- 마지막 완료 epoch: 184. epoch는 RecBole 로그와 같은 **0부터 시작**하는 표기입니다.
- 생성 시각: 2026-11-23T00:47:20.438083+09:00 (Asia/Seoul).

## 최종 테스트 지표 @20

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SASRec | 완료 | 0.13502211889308663 | 0.06971378542290754 | 73.24874067616003 | 0.2990280603183829 | 0.06347487001733103 | 0.7447725019485769 | 0.9307373839095894 |

`metrics.csv`에는 완료된 백본의 원본 최종 테스트 CSV를 바이트 그대로 복사합니다. K=10·20·50의 모든 지표와 원래 정밀도를 유지합니다. 완료 전에는 헤더만 있습니다. 검증 성능은 테스트 성능이 아닙니다.

## 모델 선택 및 시간

| 백본 | 최적 epoch | 검증 NDCG@20 | 학습 로그 시간 합계 | 검증 로그 시간 합계 |
|---|---:|---:|---|---|
| SASRec | 159 | 0.0574 | 89.355시간 (321677.84초) | 0.533시간 (1920.20초) |

시간은 원본 및 재개 로그의 실제 완료 epoch/검증에 기록된 시간을 합산했습니다. 재학습한 epoch는 포함하고, 로그 없이 중단된 epoch·데이터 구성·내보내기·중단 대기 시간은 포함하지 않습니다. 따라서 전체 실행 경과 시간과 다릅니다. 시작·재개·종료 시각은 `training-status.json` 및 `logs/resources.jsonl`에 보관합니다.

## 실험 조건과 데이터

- 데이터: 첨부 CDS & Vinyl 원본 고정 분할, train **1,305,012**, valid/test 각각 **123,876**행, 상품 **89,370**개.
- `train.csv`, `valid.csv`, `test.csv`, `item_stats.csv`, `meta.json` 등 원본 입력의 SHA-256을 최초 기록과 다시 대조했습니다. 평가 분할·원본 인기도 통계를 재계산하거나 변경하지 않았습니다.
- 윤지 고정 `src/intervene.py --method baseline --budget_frac 0.05 --seed 1`: 요청 예산 **65,251건**, 실제 편집 **0건**. 편집 전후 train 모두 1,305,012행이며 바이트 해시가 같습니다.
- 실제 학습 train SHA-256: `2df6c4204f2f70349ceb8533814aaed30243b4ebca585aec6d9e5600354cf602`.
- 공통 학습·평가: 첨부 CoSeRec 고정 소스 `src/run_backbone.py`, `src/evaluate.py`, `config/sasrec.yaml`. CPU, seed=1, 최대 300 epochs, eval_step=5, stopping_step=4, valid NDCG@20 모델 선택, Top-50, test K=10/20/50.
- 배치: train=2048, eval=4096, history length=50. 임의 축소 없음. CPU 4 threads, jemalloc.
- 고정 커밋(프로토콜 명시): yunji `2749d9c41892b3c949f1f69b6b93e79577bf6ec0`, CoSeRec `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`. 코드 전용 ZIP이므로 Git 커밋 이력 자체는 독립 검증 불가. 실제 소스 해시는 `provenance/source_sha256.json`.

## 중단·재개 이력과 재현성

첫 실행은 epoch 25 완료 후 프로세스가 사라졌습니다. epoch 24의 모델·옵티마이저·조기 종료 상태에서 epoch 25를 다시 학습했습니다. 최초 체크포인트에는 난수 상태가 없어 중단 없는 실행과 비트 단위로 같은 결과를 보장할 수 없습니다. seed=1과 학습·평가 설정은 유지했습니다. 첫 재개부터 검증 시점마다 RNG와 dataloader generator를 포함한 `resume-latest.pth`를 저장했으며, 세 번째 재개부터 매 epoch 저장으로 강화했습니다. 검증 epoch는 검증 및 조기 종료 상태 갱신 후 저장합니다. 재개 래퍼는 첨부 고정 학습·평가 소스를 수정하지 않고 실행합니다. 각 재개 근거와 상태는 `provenance/` 및 `training-status.json`에 있습니다.

## 가중치 및 Top-50 보관

- [GitHub Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/cds-vinyl-session-l-sasrec-baseline-s1-2dcd4b384685)
- [실제 Top-50에 사용한 최적 .pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-vinyl-session-l-sasrec-baseline-s1-2dcd4b384685/SASRec-seed1-best.pth) — epoch 159, 69,923,894 bytes, SHA-256 `2dcd4b38468566072d20f0cee933c90003462e014edc73cc919e942f7ef80b22`.
- [Top-50 CSV gzip](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-vinyl-session-l-sasrec-baseline-s1-2dcd4b384685/SASRec-seed1-topk.csv.gz) — 123,876명 × 50개 = 6,193,800행. SHA-256 `4c11ea2ca31339d7ccd2441848cc570e98ea7d07c989fac6125a5fb4c5e54fb7`.
- 압축 해제: `gzip -dk SASRec-seed1-topk.csv.gz`. 원본 CSV SHA-256 `c3a3f622ba4971bd14337885cb53858ad6946afe1f6955f8fad7ffd9abc73251`.
- weights.json은 기존 다섯 키를 유지하고 `download_url`, `release_url`을 추가했습니다. 실제 파일 내용과 최적 epoch를 manifest, 복원 로그 및 체크포인트 config로 대조했습니다.
- 큰 바이너리는 Git 이력에 넣지 않고 Release 첨부파일로 보관합니다.

## 누락 및 전달 범위

- 요청한 최종 산출물 누락 없음.
- 프로토콜 근거는 제공된 `youngmin_protocol_only.zip`의 README.md, run_experiments.py, apply_methods.py, sources.json입니다. 네 파일과 해시는 `provenance/youngmin_protocol/` 및 `provenance/protocol-reference.json`에 포함했습니다. ZIP에는 session_D 실제 폴더가 없으므로 결과 디렉터리와 weights 배열은 사용자가 명시한 구조를 적용했습니다. 이 전달본은 로컬 결과 폴더이며 원격 브랜치 커밋/푸시는 수행하지 않았습니다.

## GitHub 게시 검증

`yeji` 브랜치에 저장하고 Release 첨부파일의 크기 및 SHA-256을 검증했습니다. 별도 QA 환경에서 저장소 테스트 115개 및 합성 데이터 smoke_pipeline을 통과했습니다. 이 합성 스모크 수치는 CDS 최종 실험 지표와 구분하며 최종 테스트 원본은 metrics.csv입니다. 인증 설정·토큰은 결과 또는 Git 이력에 포함하지 않았습니다. 검증 근거는 provenance/publication-checks.json에 있습니다.
