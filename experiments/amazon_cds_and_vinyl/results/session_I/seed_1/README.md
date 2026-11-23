# CDS & Vinyl · Session I · Seed 1

담당 조건: **random_add × SASRec** 한 건. 상태: **completed**. 생성 시각(UTC): 2026-11-22T13:37:40.670269+00:00.

## 테스트 지표 @20

완료된 최종 테스트 결과만 아래 표와 `metrics.csv`에 반영합니다. CSV는 원본 평가 CSV를 바이트 그대로 복사해 K=10·20·50의 모든 지표와 원래 정밀도를 유지합니다.

| Backbone | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Tail support@20 | Gini@20 | Coverage@20 |
|---|---|---|---|---|---|---|---|---|
| SASRec | 0.13021085601730764 | 0.06745418032922386 | 73.50361571248668 | 0.27868998030288356 | 0.056849364529173885 | 55392.0 | 0.7641031085480583 | 0.9175338480474432 |

## 학습 상태와 소요 시간

| Backbone | 상태 | 최적 epoch (0부터) | 검증 NDCG@20 | 마지막 완료 epoch (0부터) | 로그상 학습+검증 시간 |
|---|---|---|---|---|---|
| SASRec | completed | 134 | 0.0557 | 159 | 92시간 2분 51.58초 |

진행 중의 최적 epoch/검증 점수는 현재까지의 관측값입니다. epoch 번호는 RecBole 로그 및 manifest와 같은 0-based입니다. 소요 시간은 모든 시도의 실제 epoch 학습 시간과 검증 시간 합계이며 중단 후 재계산한 epoch도 포함합니다. 데이터 준비·Top-50 내보내기·최종 평가·환경 중지 시간은 이 합계에 포함하지 않습니다. 원시 시작·중단·재개 시각은 `training-status.json`, 계산 내역은 `timing.json`을 참고하세요.

## 실험 조건과 재개 이력

- 원본 train 1,305,012행; 요청·적용 편집 각각 65,251건; 편집 train 1,370,263행. seed=1, budget_frac=0.05.
- 윤지 첨부 코드 `src/intervene.py --method random_add`로 한 번 생성한 편집 train을 그대로 사용했습니다. 원본 valid/test/item_stats/meta를 보존했습니다.
- 첨부 CoSeRec `src/run_backbone.py`, `src/evaluate.py`, `config/sasrec.yaml`을 공통 사용했습니다. CPU, 최대 300 epochs, eval_step=5, stopping_step=4, 검증 NDCG@20 모델 선택, topk=50, 최종 K=10/20/50.
- YAML 배치: train=2048, evaluation=4096; 길이=50. 데이터·배치·검증 설정 축소 없음.
- 환경 중단 뒤 epoch 19의 모델·optimizer·조기 종료 상태를 복원하여 epoch 20부터 재개했습니다. epoch 20–21은 재계산했습니다. 원래 체크포인트에 난수 상태가 없으므로 무중단 실행과 비트 단위로 동일하지 않습니다. 재개 어댑터는 고정 학습 소스를 수정하지 않고 실행합니다. 실제 명령·재개 차이는 상태 파일과 로그에 기록했습니다.
- 현재까지 재개 시도 3회. 최근 재개 시작 epoch(0-based): 83. 두 번째 환경 중단 뒤에는 epoch 57 복구 파일에서 epoch 58로 재개합니다. 이 파일에는 전역 난수 상태가 있지만 데이터로더 generator 상태는 없어 해당 차이를 별도로 기록했습니다. 이후 복구 파일에는 데이터로더 상태도 보존합니다.
- 프로토콜 기재 커밋: CoSeRec `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`, Yunji `2749d9c41892b3c949f1f69b6b93e79577bf6ec0`. 첨부 ZIP에는 Git 메타데이터가 없어 커밋 동일성을 독립 검증할 수 없으며, 소스별 해시는 `provenance.json`에 있습니다.
- 기존 CDS 최종 결과가 첨부되지 않아 신규 학습 1건, 완료 결과 재사용 0건으로 시작했습니다.

## 가중치와 Top-50 보관

Top-50 생성에 실제 사용한 파일: `/workspace/cds_random_add_sasrec/run/recovery/best.pth`. 별도 보존본: `/workspace/exports/session_I-SASRec-best.pth`. SHA-256: `562f0b172d6a3a1efe822d5b6dec7bc1eb828b197c8fd95086b90add573f2fbb`.

`weights.json`은 JSON 배열이며 각 완료 항목의 키는 `backbone`, `checkpoint`, `bytes`, `sha256`, `local_path`입니다. 체크포인트의 epoch/검증 점수, 실제 최적 가중치 복원 로그, Top-50 내보내기 성공 로그가 모두 일치해야 등록합니다.

최종 가중치의 별도 다운로드 경로: `/workspace/exports/session_I-SASRec-best.pth`.
최종 추천의 원본 경로: `/workspace/cds_random_add_sasrec/run/topk.csv`.
추천 압축 다운로드: `/workspace/exports/session_I-SASRec-topk.csv.gz`. 복원: `gzip -dc session_I-SASRec-topk.csv.gz > topk.csv`.
seed 1 결과 폴더 ZIP: `/workspace/exports/session_I-seed1.zip`. 실제 `.pth`와 `topk.csv`는 이 결과 ZIP에 중복 포함하지 않습니다. 현재 확인된 다운로드 용량 제한은 없어 분할하지 않았습니다.

## 누락 및 형식

누락된 필수 최종 산출물 없음.

첨부 `youngmin_protocol_only.zip`의 README·실행 스크립트·sources.json을 기준으로 담당 I, 공통 학습/평가 조건, 로그·출처·완료 결과의 구분을 적용했습니다. 참고 원문 4개는 `protocol/`, 원문 해시와 적용 내역은 `protocol-reference.json`에 보관합니다. `training-status.json`에는 영민 실행 스크립트처럼 `shard`, `planned_training_runs`, `selected_methods`, `selected_backbones`, `runs`도 포함합니다. 결과 폴더와 weights 배열의 세부 규격은 이번 사용자 요청을 따릅니다. 해당 ZIP은 session_D를 참조하지만 실제 session_D 폴더나 weights.json 예시는 포함하지 않습니다. Git 체크아웃 없이도 이 프로토콜을 참고해 정리할 수 있으며, `yeji` 브랜치의 `session_I/seed_1/`에 게시했습니다. 현재 `youngmin` 브랜치에도 요청한 Baby Products session_D 경로는 없어 첨부 프로토콜과 요청 형식을 적용했습니다.

`manifests/`는 원본 manifest와 관측 상태, `logs/`는 실제 원본 학습/재개/평가/자원 기록입니다. `data-meta.json`은 원본 meta 복사본, `data-sha256.json`은 원본 5개 입력 파일의 검증한 SHA-256, `edited-train-sha256.json`은 실제 사용한 편집 train의 SHA-256입니다.

자동 정리는 학습 종료 상태를 감시해 최종 산출물 검증 후 이 폴더와 ZIP을 갱신합니다. 감시기·학습 프로세스는 실행 환경이 중지되면 함께 중지될 수 있으므로 상태 파일의 생성 시각과 실제 프로세스 상태도 확인해야 합니다. 최종 결과가 검증되기 전에는 완료로 표기하지 않습니다.

## GitHub 다운로드

- [Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/cds-session-I-random-add-SASRec-seed-1)
- [최적 가중치 best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-session-I-random-add-SASRec-seed-1/session_I-SASRec-best.pth)
- [Top-50 topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-session-I-random-add-SASRec-seed-1/session_I-SASRec-topk.csv.gz)

`weights.json`의 5개 키를 유지하며 `checkpoint`에는 Release 다운로드 URL, `local_path`에는 실제 로컬 보존본 경로를 기록했습니다. 원래 학습 체크포인트 경로는 manifest·로그·Top-50 검증 기록에 보존했습니다. Release 파일의 크기 및 서버 SHA-256이 로컬 검증값과 일치함을 확인했습니다. seed 2·3은 별도 순차 큐에서 실행하며 이 폴더에는 seed 1 완료 결과만 포함합니다.
