# CDS & Vinyl · Session H · repeat_add × SASRec

## 상태

**중단. 완료 0개 / 진행 0개 / 중단 1개 / 실패 확정 0개.** 담당 조건은 1개이며 학습 시도는 2회입니다. 완료 결과 재사용은 0건입니다. 두 시도 모두 runner·trainer 프로세스가 없고 최종 테스트 CSV 및 topk.csv가 없습니다. 종료 원인은 확인되지 않았습니다. 마지막 자원 로그의 OOM·OOM-kill 횟수는 두 시도 모두 0입니다. 관찰 시각(UTC): 2026-11-17T07:55:14.769618+00:00.

이번 요청에서는 상태와 기존 산출물을 정리했으며, 세 번째 학습은 시작하지 않았습니다. 중단은 정상적인 조기 종료나 완료로 취급하지 않습니다.

## 최종 테스트 지표 @20

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 |
|---|---|---|---|---|---|---|---|---|
| SASRec | 중단·미평가 | — | — | — | — | — | — | — |

metrics.csv는 K=10·20·50 전체 지표의 헤더만 있으며 데이터 행은 0개입니다. 검증 점수를 테스트 지표로 대체하지 않았고, 미평가 값을 0으로 채우지 않았습니다. 최종 테스트 CSV 원본이 없어 정밀도를 보존해 합칠 결과가 없습니다.

## 최적 체크포인트와 소요 시간

| 시도 | 상태 | 마지막 완료 epoch | 저장된 최적 epoch(시점 기준) | 검증 NDCG@20 | 관찰 실행 시간 하한(HH:MM:SS) | 완료 epoch의 학습 시간 합 |
|---|---|---:|---:|---:|---|---|
| 1 | 중단 | 20 | 19 | 0.0551 | ≥ 12:19:19 | 11:57:00 |
| 2 | 중단 | 16 | 14 | 0.0541 | ≥ 09:32:49 | 09:26:57 |

epoch 번호는 고정 코드의 **0부터 시작하는 번호**입니다. 최적 epoch는 각 .pth 내부의 epoch와 best_valid_score를 직접 읽어 로그와 대조했습니다. 따라서 시도 1은 21개, 시도 2는 17개 epoch가 완료됐습니다. 위 점수는 중단 시점까지의 검증 점수이며 최종 모델 선택·테스트 결과가 아닙니다.

관찰 실행 시간은 started_utc부터 마지막 heartbeat까지의 하한입니다. 실제 종료 시각과 총 소요 시간은 알 수 없습니다. 완료 epoch의 학습 시간 합은 실제 로그의 training time 합이며 전처리·검증·미완료 epoch 시간은 포함하지 않습니다. 로그의 시각 문자열은 원문 그대로 보존했고, UTC 실행 시각은 training-status.json에 있습니다.

## 실험 조건

- 원본 train 1,305,012행, valid/test 각 123,876행, item_stats 89,370행. 원본 meta.json과 평가 분할·인기도 통계의 SHA-256이 최초 입력 기록과 일치합니다.
- 윤지 src/intervene.py --method repeat_add --budget_frac 0.05 --seed 1. 요청 65,251건 / 실제 추가 65,251건 / 편집 후 train 1,370,263행. 같은 편집 train을 두 시도 모두 사용했습니다.
- CoSeRec 첨부 src/run_backbone.py, src/evaluate.py, config/sasrec.yaml을 공통 코드로 사용합니다. 고정 소스 파일은 변경하지 않았습니다.
- CPU, seed 1, 최대 300 epochs, eval_step 5, stopping_step 4, 검증 NDCG@20 모델 선택, topk 50, 최종 ks 10 20 50. 후자의 추천 생성·테스트 평가는 도달하지 못했습니다.
- YAML 유지: train_batch_size 2048, eval_batch_size 4096, MAX_ITEM_LIST_LENGTH 50, hidden_size 64, CE loss, learning_rate 0.001. 배치·데이터·검증 설정을 줄이지 않았습니다. 실행환경은 CPU 4코어, RAM 16GiB이며 jemalloc과 4개 수치연산 스레드를 사용했습니다.
- 프로토콜 명시 소스 커밋: yunji 2749d9c41892b3c949f1f69b6b93e79577bf6ec0, method/coserec 9cf11dda8828b9aabf1a92ebcd8284789b05da2e. 코드 ZIP에 Git 이력이 없어 커밋 동일성 자체는 독립 검증하지 못했고 첨부 소스별 SHA-256을 보관했습니다.
- 두 번째 시도는 고정 entry point에 resume-training 옵션이 없어 seed 1로 처음부터 재시작한 기록입니다. 원래 시도의 체크포인트와 로그는 보존했습니다.

## 가중치·Top-50 보관 위치

weights.json은 요청한 JSON 배열 형식이며 **빈 배열 []**입니다. Top-50 생성에 실제 사용한 최적 .pth가 아직 없기 때문입니다. 아래 두 파일은 중간 체크포인트이며 최종 결과로 사용하지 않습니다. 각 파일은 전체 state_dict·optimizer·config를 포함한 원본 .pth 그대로 별도 다운로드 파일로 보존했습니다.

| 시도 | 중간 가중치 다운로드 파일 | 원본 보관 위치 |
|---|---|---|
| 1 | SASRec-attempt-01-INCOMPLETE.pth | /workspace/experiment_h/attempts/attempt-01/recbole_ckpt/SASRec-Nov-16-2026_06-09-23.pth |
| 2 | SASRec-attempt-02-INCOMPLETE.pth | /workspace/experiment_h/runs/repeat_add-5pct-SASRec-s1/recbole_ckpt/SASRec-Nov-17-2026_01-25-30.pth |

별도 다운로드 경로: /workspace/downloads/session_H/. partial-checkpoints.json은 backbone, checkpoint, bytes, sha256, local_path 키의 배열입니다. 최종 weights.json과 구분합니다. 다운로드 경로와 해시는 downloads.json, 체크포인트 내부 검증 결과는 checkpoint-inspection.json에 있습니다. .pth는 결과 폴더 ZIP에 포함하지 않았습니다. topk.csv가 생성되지 않아 별도 Top-50 다운로드 파일도 없습니다. 파일 분할은 필요하지 않았습니다.

## 파일과 누락 사항

- manifests/SASRec-intervention-original.json: 편집 코드가 쓴 원본 manifest 그대로. manifests/SASRec.json: 원본 편집 정보에 실행 상태·설정·시도별 검증 정보를 추가한 정리본입니다. 학습이 완료되지 않아 run_backbone의 최종 manifest 확장은 없습니다.
- logs/attempt-01/, logs/attempt-02/: 실제 학습·자원·runner 로그와 마지막 heartbeat 상태 원본입니다. 설치·편집 로그는 존재하는 시도에 함께 보관했습니다.
- data-meta.json은 원본 meta.json 그대로, data-sha256.json은 원본 입력 파일 해시입니다. edited-train-sha256.json은 실제 두 시도에 사용한 편집 train의 경로·행 수·예산·SHA-256입니다. 대용량 편집 train 원본은 /workspace/experiment_h/runs/repeat_add-5pct-SASRec-s1/train_edited.csv에 보관합니다.
- 누락: 최종 테스트 CSV, Top-50 topk.csv, Top-50에 실제 사용한 최종 가중치, 정상 종료 시각 및 최종 총 소요 시간. 누락된 파일은 합성하지 않았습니다.
- 제공된 youngmin ZIP에는 프로토콜 파일만 있고 실제 session_D 결과 폴더나 Git 저장소는 없습니다. 요청한 상대경로 구조를 로컬에 생성했으며 youngmin 브랜치 커밋·푸시는 수행하지 않았습니다.

결과 폴더: experiments/amazon_cds_and_vinyl/results/session_H/. ZIP은 이 저장소 상대경로를 보존합니다. SHA256SUMS.txt로 ZIP을 푼 폴더 내부 파일의 무결성을 확인할 수 있습니다.
