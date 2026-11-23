# CDS & Vinyl · Session H · seed 1 · repeat_add × SASRec

현재 상태: **completed**. 첫 두 시도는 중단됐고 세 번째 실행은 체크포인트에서 재개했습니다. 상태 관찰(UTC): 2026-11-20T12:26:20.044475+00:00.

## 테스트 지표 @20

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Tail support@20 | Gini@20 | Coverage@20 |
|---|---|---|---|---|---|---|---|---|---|
| SASRec | completed | 0.13522393361103038 | 0.07019034801193157 | 68.4050724111208 | 0.3094978042558688 | 0.06537045060658579 | 55392.0 | 0.7318958855786633 | 0.9446906120622133 |

완료 여부: True. 완료 전에는 metrics.csv에 완료 결과 행이 없으며 weights.json은 []입니다. 완료 후 metrics.csv는 최종 테스트 CSV를 재직렬화 없이 복사해 K=10·20·50 전체 지표와 정밀도를 유지합니다. 최종 .pth와 topk.csv.gz는 /workspace/downloads/session_H/에 따로 보관합니다.

## 재개와 검증

재개 원본: /workspace/experiment_h/attempts/attempt-01/recbole_ckpt/SASRec-Nov-16-2026_06-09-23.pth. epoch 19(0부터 시작)의 모델·옵티마이저·best_valid_score=0.0551·cur_step=0을 복원하고 epoch 20부터 학습합니다. 두 번째 시도의 epoch 14보다 앞선 첫 시도의 체크포인트입니다. 원래 체크포인트에는 난수 상태가 없어 중단 전과 비트 단위로 동일한 난수 흐름을 복원할 수 없습니다. seed 1을 유지하며, 재개 이후에는 매 epoch 종료 때 난수·데이터 로더 generator·옵티마이저·조기 종료 카운터를 latest-resume.pth에 함께 저장합니다. 최적 검증 가중치는 별도 best-resumed.pth에 유지합니다.

최신 저장 진행: {"last_completed_epoch": 184, "next_epoch": 185, "cur_step": 5, "best_valid_score": 0.0572, "latest_checkpoint": "/workspace/experiment_h/runs/repeat_add-5pct-SASRec-s1/recbole_ckpt/latest-resume.pth", "best_checkpoint": "/workspace/experiment_h/runs/repeat_add-5pct-SASRec-s1/recbole_ckpt/best-resumed.pth", "updated_utc": "2026-11-20T12:18:48.957213+00:00", "rng_states_saved": true}.
최종 최적 epoch: 159. 최종 검증 NDCG@20: 0.0572.
재개 시작(UTC): 2026-11-17T08:02:43.024505+00:00. 마지막 상태 갱신(UTC): 2026-11-20T12:20:21.205965+00:00. 종료(UTC): 2026-11-20T12:20:20.902710+00:00.
재개 실행 소요 시간(학습·추천·평가 포함): 3 days, 4:17:37.878205.
이전 시도별 소요 시간·최적 epoch·검증 점수와 원본 .pth 위치는 provenance/README-before-resume.md 및 checkpoint-inspection.json에 보관합니다.

## 실험 조건과 출처

원본 train 1,305,012행 / valid·test 각 123,876행 / item_stats 89,370행. repeat_add 요청·실제 추가 각 65,251건, 편집 후 train 1,370,263행. 편집 train의 SHA-256과 원본 분할·통계는 변경하지 않았습니다.

CPU, seed 1, 최대 총 300 epochs, eval_step 5, stopping_step 4, 검증 NDCG@20 선택, top-50, 최종 ks=10·20·50. train_batch_size 2048, eval_batch_size 4096, MAX_ITEM_LIST_LENGTH 50, hidden_size 64, CE loss, learning_rate 0.001을 유지합니다.

첨부 CoSeRec src/run_backbone.py·src/evaluate.py·config/sasrec.yaml과 윤지 편집 소스를 변경하지 않았습니다. 재개 동작은 별도 resume_backbone.py가 모델·옵티마이저 상태를 복원한 다음 원본 run_backbone.py의 학습·모델 선택·추천 생성 경로를 실행합니다. 재개 어댑터와 복원 확인 자료는 provenance/에 있습니다. YAML·데이터·배치·검증 설정을 축소하지 않았습니다.

## 파일·누락 및 알림

manifests/는 백본별 manifest, logs/attempt-03-resumed/는 실제 현재 로그입니다. 이전 로그는 logs/attempt-01/, logs/attempt-02/에 있습니다. data-meta.json·data-sha256.json·edited-train-sha256.json은 원본 메타·입력 해시·실제 편집 train 해시입니다.

요청한 최종 결과·가중치·Top-50 파일의 누락 없음. 학습은 epoch 184에서 조기 종료됐으며 최적 epoch 159를 사용했습니다. 원래 Git 저장소와 session_D 폴더는 제공되지 않아 요청 상대경로에 로컬 정리했으며 브랜치 커밋·푸시는 하지 않았습니다.

중단 감지는 프로세스와 heartbeat를 함께 확인합니다. 실행 환경 전체가 내려가면 내부 감시도 종료되므로 즉시 알림을 보장할 수 없습니다. 외부 알림 자동화의 상태와 주기는 notification-config.json에 기록합니다.

## GitHub 업로드 상태

[Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/cds-vinyl-H-repeat-add-SASRec-seed-1) · [최적 가중치](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-vinyl-H-repeat-add-SASRec-seed-1/SASRec-best-final.pth) · [Top-50 CSV 압축본](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-vinyl-H-repeat-add-SASRec-seed-1/SASRec-topk.csv.gz)

Release 첨부파일의 크기·SHA-256을 로컬 검증본과 대조했습니다.
