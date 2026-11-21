# Baby Products · 작업 J 확장 · coserec(증강 전용) × SASRec, seed 3

**상태: 완료(`completed`), 종료 코드 0.** 학습, 최적 체크포인트 복원 후 추천(score) 생성, 평가가 모두 성공했습니다. 실패한 단계는 없습니다. **잠긴 18회 감사(seed 1) 밖의 추가 seed 실험**이며 seed 1 표에 합치지 않습니다. seed 2는 다른 머신이 맡았고 이 폴더에는 없습니다.

| 단계 | 결과 |
|---|---|
| 학습 | 성공. epoch 34에서 조기 종료(35 epoch), 최적 epoch 9 |
| 추천 생성 | 성공. 사용자 150,777명 × top-50 = 7,538,850행 (`topk.csv`, 헤더 제외) |
| 평가 | 성공. K = 10 / 20 / 50, 전체 지표는 [metrics.csv](coserec-5pct-SASRec-s3.metrics.csv) |

## 결과 (seed 3, seed 1과 나란히)

| 지표 | seed 3 | seed 1 (`session_J`) |
|---|---:|---:|
| 최적 epoch (0부터) | 9 | 9 |
| valid NDCG@20 (모델 선택) | **0.0264** | 0.0267 |
| **test NDCG@20** | **0.026164** | 0.026688 |
| test Recall@20 | 0.058172 | 0.058908 |
| test NDCG@10 / @50 | 0.021155 / 0.034263 | 0.021679 / 0.034780 |
| test Recall@10 / @50 | 0.038255 / 0.099279 | 0.038978 / 0.100009 |
| ARP@20 / APLT@20 | 817.28 / 0.03661 | 801.89 / 0.03705 |
| Gini@20 / Coverage@20 | 0.98055 / 0.35209 | 0.98061 / 0.35237 |
| Tail recall@20 | 0.005142 | 0.005632 |

- test 지표는 사용자 150,777명 전원(`n_users_with_truth` 150,777), 전체 상품 대상 순위로 계산했습니다.
- **검증 NDCG@20 경과** (5 epoch마다): epoch 4 0.0243, **9 0.0264**, 14 0.0263, 19 0.0262, 24 0.0263, 29 0.0262, 34 0.0262. epoch 9 이후 5번의 검증에서 개선이 없어 epoch 34에서 멈췄습니다. seed 1도 최적 epoch 9, 35 epoch였습니다.
- **해석 주의:** seed가 바뀌면 편집 표본과 모델 초기화·샘플링이 함께 바뀌어서 두 요인의 효과를 분리할 수 없습니다. seed 두 개로 차이의 유의성을 말할 수 없고, 이 확장 결과는 seed 간 변동의 크기를 가늠하는 참고용입니다. seed 3의 NDCG@20은 seed 1보다 약간 낮지만 이것이 유의한 차이인지는 알 수 없습니다.

## 편집 (CoSeRec 증강 전용, seed 3)

- `apply_methods.py --seed 3 --methods coserec`가 만든 편집본이 시작 전 검증을 모두 통과했습니다: `operator` = insert, `sub_frac` = 0.0, `n_edits_actual` = `budget_requested` = 46,976, `n_train_before` 939,529 → `n_train_after` 986,505 (5% 삽입, 제거·치환 0건).
- 편집 train SHA-256: `1cf9b544def5f2d907d9e7e58f4102d83ebcdb322005383ab80a75bc606e541f` ([manifest](coserec-5pct-SASRec-s3.manifest.json)의 `edited_train_sha256`). seed 1의 편집본(`b764aac9…`)과 다른 편집본이므로 해시가 다른 것이 정상입니다.
- 편집 manifest: [coserec-s3.edit-manifest.json](coserec-s3.edit-manifest.json), provenance: [coserec-s3.provenance.json](coserec-s3.provenance.json). 유사도 `cooccurrence_cosine`, top_n 20, 사용자 가중치 `history_length`, 타임스탬프 `adjacent`.
- 입력 데이터(train / valid / test / item_stats / meta)의 SHA-256은 manifest의 `data_sha256`에 있고 `session_J`의 값과 같습니다.

## 학습·실행 조건

- 설정은 줄이지 않았습니다: 최대 300 epoch, `eval_step` 5, `stopping_step` 4(러너 인자, yaml의 10보다 우선), valid NDCG@20 기준 선택, SASRec 2층·hidden 64·`max_item_list_length` 50·CE loss·lr 0.001·batch 2048. 값은 [resolved_config.json](coserec-5pct-SASRec-s3.resolved_config.json)에 있습니다. 이 파일은 RecBole의 덤프가 아니라 yaml과 러너 인자를 합친 기록입니다.
- 학습 코드: `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 고정 코드(소스 해시는 manifest의 `source_hashes`). 러너는 `experiments/baby_products/run_experiments.py --shard J --seed 3`, 저장소 커밋은 manifest의 `repo_commit`입니다.
- **`sequences.py`는 고정 코드 그대로입니다**(sha256 `48a80aac…`). 이 머신의 runtime에는 다른 작업(random_drop)용 패치가 들어 있었는데, 이번 run 전에 고정 원본으로 되돌렸습니다.
- 환경: CPU 4코어(Intel Xeon 2.10GHz), RAM 15GiB, GPU 없음(`--device cpu`), 스레드 4개, Python 3.12.3, **torch 2.15.0+cpu**, RecBole 1.2.1, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1.
- jemalloc(`LD_PRELOAD`, `MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`)을 썼습니다. 할당기만 바뀌고 결과에는 영향이 없습니다.
- 소요 시간: 2026-11-20 04:10 ~ 13:27 UTC, 약 9시간 17분(33,435초). epoch당 학습 865~1,040초(평균 944초), 검증은 회당 약 25~28초. 이 시간은 완료된 3번째 시도의 것입니다.
- pandas 3의 `ChainedAssignmentError` 경고가 로그에 나옵니다. 결측값이 없는 열의 `fillna`에서 나온 경고라 결과에 영향이 없습니다(`session_J`와 같음).

## 실행 이력 (3번 시도)

| 시도 | 기간 (UTC) | 결과 |
|---|---|---|
| 1 | 2026-11-19 22:19 ~ 11-20 00:52 이후 | 컨테이너 재시작으로 epoch 9에서 중단 ([로그](coserec-5pct-SASRec-s3.attempt1-container-restart.log.txt)) |
| 2 | 11-20 01:00 ~ 04:08 이후 | 컨테이너 재시작으로 epoch 14에서 중단 ([로그](coserec-5pct-SASRec-s3.attempt2-container-restart.log.txt)) |
| 3 | 11-20 04:10 ~ 13:27 | 완료. 위 결과가 이 시도의 것 ([로그](coserec-5pct-SASRec-s3.log.txt)) |

- 러너는 끝나지 않은 run을 처음부터 다시 시작합니다. 세 시도 모두 같은 편집본, 코드, 설정으로 실행했습니다.
- 앞선 두 시도의 epoch별 train loss와 검증 값이 완료된 시도와 소수점 끝까지 같아서(예: epoch 5는 3526.0922, epoch 14는 3363.0443, epoch 9의 valid 0.0264) 이 run은 재현됩니다.
- 끊긴 시도의 기록은 참고용이고 결과가 아닙니다. 큐 로그는 [queue-J-s3.log.txt](queue-J-s3.log.txt)에 있습니다(`COMPLETED coserec-5pct-SASRec-s3`).

## 가중치

최적 체크포인트(`SASRec-Nov-20-2026_04-11-41.pth`, sha256은 manifest의 `checkpoint_sha256`)와 추천 원본(`topk.csv`, sha256은 `topk_csv_sha256`)은 이 컨테이너의 `runs/baby_products/`에만 있고 Git에 올리지 않았습니다(`not_uploaded`).
