# Baby Products · shard H 결과 (repeat_add × SASRec, seed 1)

- 브랜치/커밋: `youngmin` @ `7d2c5949fb0dafa10e5e1c34a56fcdf6bda80765` (코드 수정 없음)
- 하드웨어: CPU 4코어, RAM 15GB, GPU 없음 (독립 클라우드 머신, 다른 shard 미실행)
- 환경: Python 3.12 venv, torch 2.15.0 (PyPI, CUDA 미사용 — download.pytorch.org 403), RecBole 1.2.1, numpy 2.5.4, pandas 3.1.1
- 데이터 검증: users 150,777 / items 36,013 / train 939,529 / valid·test 150,777 (가이드 기대값 일치), repeat_add train 986,505 (46,976 edits)
- `--shard H --dry-run`: `repeat_add SASRec seed=1 budget=5% device=cpu` 1개

## 상태
| 단계 | 결과 |
|---|---|
| 학습 | 성공. epoch 49에서 조기 종료(5회 연속 미개선), best epoch 24, valid NDCG@20 0.0251 |
| 추천 생성 | 성공. top-50, 150,777명 (`topk.csv`) |
| 평가 | 성공. K=10/20/50, exit_code 0, `training-status.json` state=completed |

## Test 지표
| K | Recall | NDCG | ARP | APLT | Tail Recall | Gini | Coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.03837 | 0.02160 | 705.87 | 0.0975 | 0.00652 | 0.9307 | 0.7240 |
| 20 | 0.05663 | 0.02619 | 654.01 | 0.0897 | 0.00904 | 0.9297 | 0.8083 |
| 50 | 0.09524 | 0.03379 | 571.81 | 0.0869 | 0.01567 | 0.9239 | 0.8950 |

Validation NDCG@20 경과: e4 0.0241 → e9 0.0247 → e14 0.0248 → e19 0.0249 → **e24 0.0251** → e29 0.0250 → e34 0.0250 → e39 0.0248 → e44 0.0250 → e49 0.0247 (stop).

## 실행 중 변경 사항 (설정·데이터 변경 없음)
- 첫 시도(glibc malloc)는 epoch 0에 1,642초. 작업 K 공유에 따라 epoch 0 완료 직후(체크포인트 없음) 중단하고
  `LD_PRELOAD=libjemalloc.so.2`, `MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`로 재시작.
  재시작 후 page fault 0, sys 0초, epoch당 약 900~1,080초. epoch 0 train loss는 두 시도 모두 3811.9718로 동일.
  로그는 덮어쓰지 않고 `=== RESTART ... ===` 표시 후 이어서 기록.
- 학습 시간: 재시작 후 약 13.5시간 (2026-11-14 12:33 → 2026-11-15 02:05 UTC).
- 경고: pandas 3 Copy-on-Write의 `ChainedAssignmentError`(RecBole `fillna(inplace=True)`)가 출력되나, 결측 셀/빈 시퀀스가 0개라 영향 없음.
- 참고: RecBole 조기 종료는 `cur_step > stopping_step`이므로 stopping_step=4에서 **5회** 연속 미개선 시 종료되고, 동점(`>=`)은 개선으로 처리됨.

## 파일
- `repeat_add-5pct-SASRec-s1.csv` — 지표 CSV (완료 CSV 1개)
- `training-status.json` — 큐 상태 (planned_training_runs=1, completed)
- `logs/` — 학습/평가 로그, 큐 로그, 개입 로그
- `run-manifest.json`, `intervention-manifest.json`, `intervention-provenance.json`
- top-50 추천(`topk.csv`, 323MB)은 용량 때문에 커밋하지 않음. 해시는 `SHA256SUMS` 참고
- `SHA256SUMS` — 원본 topk.csv, 지표 CSV, train_edited.csv 해시
