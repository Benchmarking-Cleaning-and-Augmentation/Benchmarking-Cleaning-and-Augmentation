# CDS & Vinyl — 담당 G: uniform_prune × SASRec

작성 시각: 2026-11-22T03:11:28+09:00 (한국시간). 상태: **완료**. 완료된 백본: 1/1.

담당 G seed 1의 완료 결과입니다. 게시 대상은 `yeji` 브랜치의 `experiments/amazon_cds_and_vinyl/results/session_G/seed_1/`입니다. seed 2·3은 별도 실행이며 이 폴더에 포함하지 않습니다.

## 최종 테스트 @20

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Gini@20 | Coverage@20 | Tail Recall@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SASRec | 완료 | 0.13155897833317187 | 0.06765127365883428 | 72.33759364202912 | 0.29671526365074746 | 0.7485721636571583 | 0.9327738614747678 | 0.060857163489312534 |

`metrics.csv`에는 완료된 최종 테스트만 기록합니다. 원본 최종 CSV를 바이트 단위로 복사해 K=10·20·50의 전체 지표와 원래 정밀도를 유지했습니다.

## 모델 선택과 소요 시간

| 백본 | Top-50에 실제 사용한 최적 epoch | 검증 NDCG@20 | 완료한 epoch 수 |
|---|---:|---:|---:|
| SASRec | 134 (0부터 시작; 실제 135번째) | 0.0546 | 160 |

- 누적 완료 학습 로그 시간: 124시간 15분 50.88초. 재계산된 epoch를 포함합니다.
- 누적 검증 로그 시간: 0시간 42분 55.86초.
- 관측된 누적 학습·검증 시간 하한: 124시간 58분 46.74초. 중단·진행 중 epoch와 전처리/추천/최종 평가 시간은 제외됩니다.
- 최초 학습 시작부터 완료까지 경과: 138시간 14분 9.78초. 환경 중단 대기 시간을 포함하며 실제 계산 시간과 다릅니다.
- 원시 로그와 `timing.json`을 함께 보관합니다. 원시 학습 로그의 시각은 실행 환경의 UTC+8이며 README 작성 시각은 한국시간(UTC+9)입니다. 조기 종료와 최대 epoch가 충족되기 전까지 잠정 결과는 최종 결과가 아닙니다.

## 고정 조건과 재개 이력

- 담당 G만 실행: `uniform_prune × SASRec`, CPU, seed 1, 원본 train 1,305,012행.
- yeji `src/interventions/uniform_prune.py --budget_frac 0.05 --seed 1`: 요청/실제 삭제 모두 65,251건, 편집 후 1,239,761행. 기존 편집 파일을 재사용했습니다.
- 원본 train/valid/test/item_stats/meta 해시는 재확인했습니다. 평가 분할 및 원본 인기도 통계 유지.
- 첨부 CoSeRec `run_backbone.py`, `evaluate.py`, `config/sasrec.yaml` 유지. 최대 300 epochs, eval_step=5, stopping_step=4, 검증 NDCG@20 모델 선택, topk=50, 최종 K=10·20·50.
- train_batch_size=2048, eval_batch_size=4096, max history=50. 배치·데이터·검증 설정 축소 없음.
- 최초 시도는 6명의 train 기록 전체 삭제로 테스트 시퀀스가 누락되어 학습 전 실패했습니다. 사용자 승인으로 `sequences.py`만 yeji 파일로 교체했고, validation-only 기록으로 이들의 테스트 입력을 만들었습니다. validation 기록을 학습 예제로 추가하지 않았습니다. 기존 학습·검증 시퀀스는 동일하며 전체 테스트 123,876명이 유지됩니다.
- 환경 중단 후 첫 재개는 epoch 9 체크포인트에서 epoch 10부터 진행했습니다. 기존 RNG 미저장으로 연속 실행과 난수 경로가 달라질 수 있습니다. 이 이력은 삭제하지 않았습니다.
- 이후 복구 파일에는 모델·옵티마이저·조기 종료·Python/NumPy/Torch/loader RNG 상태를 포함합니다. 두 번째 재개는 epoch 19에서 epoch 20부터이며 RNG를 복원합니다. 상세 preflight/restored-state는 `logs/session_*`에 보관합니다.
- 프로토콜 선언 커밋: yeji `9a6af506111f0dec3421f71347b54ed6cbe58610`, CoSeRec `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`. ZIP에는 Git 이력이 없어 커밋 자체는 직접 검증할 수 없으며 실행 소스 해시는 `provenance/`에 보관합니다.

## 가중치와 추천 파일

`weights.json`은 실제 Top-50 생성에 사용한 최적 .pth의 메타데이터를 기록한 JSON 배열입니다. 로그의 복원 파일/epoch, manifest, 실제 .pth와 SHA-256을 대조했습니다.

- 가중치 다운로드 파일: `/workspace/downloads/session_G/SASRec-resumed-best.pth`
- 원본 가중치 보관 위치: `/workspace/cds_G_retry/runs/uniform_prune-5pct-SASRec-s1/recbole_ckpt/SASRec-resumed-best.pth`
- 복구용 체크포인트: `/workspace/cds_G_retry/recovery/latest.pth` (최적 모델과 별개).
- Top-50 다운로드 파일: `/workspace/downloads/session_G/SASRec-topk.csv`
- `downloads.json`에 별도 다운로드의 경로·bytes·SHA-256을 보관합니다. 실제 .pth와 topk.csv는 결과 폴더 ZIP에 포함하지 않습니다. 현재 분할은 필요하지 않습니다. 결과 ZIP은 저장소 루트에서 `unzip session_G_results.zip`으로 풀면 요청 경로가 복원됩니다.

## 파일 구성 및 누락

- `README.md`, `metrics.csv`, `manifests/SASRec.json`, `logs/`, `training-status.json`.
- `data-meta.json`, `data-sha256.json`, `edited-train-sha256.json`, `weights.json`.
- 추가 검증 자료: `provisional-weights.json`, `checkpoint-verification.json`, `downloads.json`, `timing.json`, `provenance/`.
- 필수 최종 테스트 CSV와 topk.csv가 모두 확인되었습니다.
- 이 결과 묶음에는 원본 데이터와 편집 train의 실물을 넣지 않고 해시와 경로를 보관합니다. 편집 train 원본은 `/workspace/cds_G_retry/runs/uniform_prune-5pct-SASRec-s1/train_edited.csv`에 있습니다.
- 별도 자동화가 1시간마다 담당 G의 실제 프로세스와 상태를 확인하며, 중단을 감지하면 알리고 최신 상태에서 재개합니다. 실시간 이벤트 알림은 지원되지 않습니다.
- 학습/평가가 정상 종료되면 실행 큐가 `build_session_G.py`를 호출해 이 폴더와 ZIP을 갱신합니다. 환경이 다시 종료되면 자동 갱신도 멈추므로 마지막 상태와 체크포인트를 기준으로 확인해야 합니다.

## GitHub Release 자산

게시 준비 완료. 실제 Release 업로드 후 검증된 링크를 기록합니다. 최적 `.pth`는 복구용 latest.pth와 별개이며, Top50은 `SASRec-s1-topk.csv.gz`를 압축 해제해 사용합니다.
