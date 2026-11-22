# Baby Products · 작업 I 확장 · random_add × SASRec, seed 3

**상태: 완료(`completed`), 종료 코드 0.** 학습, 최적 체크포인트 복원 후 추천(score) 생성, 평가가 모두 성공했습니다. 실패한 단계는 없습니다. 큐 로그에 `COMPLETED random_add-5pct-SASRec-s3`가 있습니다. **잠긴 18회 감사(seed 1) 밖의 추가 seed 실험**이며 seed 1 표에 합치지 않습니다. seed 2는 다른 머신이 맡았고 이 폴더에는 없습니다.

| 단계 | 결과 |
|---|---|
| 학습 | 성공. epoch 59에서 조기 종료(60 epoch), 최적 epoch 34 |
| 추천 생성 | 성공. 사용자 150,777명 × top-50 = 7,538,850행 (`topk.csv`, 헤더 제외) |
| 평가 | 성공. K = 10 / 20 / 50, 전체 지표는 [metrics.csv](random_add-5pct-SASRec-s3.metrics.csv) |

## 결과 (seed 3, seed 1과 나란히)

| 지표 | seed 3 | seed 1 (`session_I`) |
|---|---:|---:|
| 최적 epoch (0부터) | 34 | 24 |
| valid NDCG@20 (모델 선택) | **0.0263** | 0.0262 |
| **test NDCG@20** | **0.026445** | 0.026746 |
| test Recall@20 | 0.058398 | 0.058875 |
| test NDCG@10 / @50 | 0.021525 / 0.034580 | 0.021805 / 0.034964 |
| test Recall@10 / @50 | 0.038792 / 0.099697 | 0.039223 / 0.100606 |
| ARP@20 / APLT@20 | 762.99 / 0.07546 | 780.80 / 0.06564 |
| Gini@20 / Coverage@20 | 0.94411 / 0.79668 | 0.95494 / 0.72363 |
| Tail recall@20 | 0.008258 | 0.007791 |

- test 지표는 사용자 150,777명 전원(`n_users_with_truth` 150,777), 전체 상품 대상 순위로 계산했습니다.
- **검증 NDCG@20 경과** (5 epoch마다): epoch 4 0.0238, 9 0.0259, 14 0.0260, 19 0.0259, 24 0.0259, 29 0.0260, **34 0.0263**, 39 0.0261, 44 0.0260, 49 0.0259, 54 0.0260, 59 0.0261. epoch 34 이후 5번의 검증(39~59)에서 개선이 없어 epoch 59에서 멈췄습니다. RecBole은 점수가 최고와 같거나 높으면 개선으로 치므로(`utils.py`의 `value >= best`) epoch 14의 0.0260과 같았던 epoch 29에서 종료 카운터가 한 번 되돌려졌고, epoch 34에서 최고가 갱신됐습니다. 로그의 점수는 소수 4자리로 반올림된 값입니다.
- **해석 주의:** seed가 바뀌면 편집 표본과 모델 초기화·샘플링이 함께 바뀌어서 두 요인의 효과를 분리할 수 없습니다. seed 두 개로 차이의 유의성을 말할 수 없고, 이 확장 결과는 seed 간 변동의 크기를 가늠하는 참고용입니다. 순위 지표(NDCG, Recall)는 두 seed가 가깝고, Gini·Coverage·APLT 같은 인기·다양성 지표는 차이가 더 큽니다. 이 차이가 편집 표본 때문인지 모델 seed 때문인지, 유의한지는 알 수 없습니다.

## 편집 (random_add, seed 3)

- `apply_methods.py --seed 3 --methods random_add`가 만든 편집본이 시작 전 검증을 모두 통과했습니다: `seed` 3, `direction` add, `n_edits_actual` = `budget_requested` = 46,976, `n_train_before` 939,529 → `n_train_after` 986,505 (5% 추가).
- 편집 train SHA-256: `51935b53c4e8da66e6e96d9da30a818208eccfbf31a2ed0041dc95bebb5d57cc` ([manifest](random_add-5pct-SASRec-s3.manifest.json)의 `edited_train_sha256`). seed 1의 편집본(`5b79beeb…`)과 다른 편집본이므로 해시가 다른 것이 정상입니다.
- 편집 manifest: [random_add-s3.edit-manifest.json](random_add-s3.edit-manifest.json), provenance: [random_add-s3.provenance.json](random_add-s3.provenance.json).
- 입력 데이터(train / valid / test / item_stats / meta)의 SHA-256은 manifest의 `data_sha256`에 있습니다.

## 학습·실행 조건

- 설정은 줄이지 않았습니다: 최대 300 epoch, `eval_step` 5, `stopping_step` 4(러너 인자, yaml의 10보다 우선), valid NDCG@20 기준 선택, SASRec 2층·hidden 64·`max_item_list_length` 50·CE loss·lr 0.001·batch 2048. 값은 [resolved_config.json](random_add-5pct-SASRec-s3.resolved_config.json)에 있습니다. 이 파일은 RecBole의 덤프가 아니라 yaml과 러너 인자를 합친 기록입니다.
- 학습 코드: `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 고정 코드(소스 해시는 manifest의 `source_hashes`). 러너는 `experiments/baby_products/run_experiments.py --shard I --seed 3 --device cpu`, 저장소 커밋은 `0f3f141b84ba824b9e96f47802da6901790ed058`(manifest의 `repo_commit`)입니다.
- **`sequences.py`는 고정 코드 그대로입니다**(sha256 `48a80aac…`).
- 환경: CPU 4코어(Intel Xeon 2.10GHz), RAM 15GiB, GPU 없음(`--device cpu`), 스레드 4개, Python 3.12.3, **torch 2.15.0+cpu**, RecBole 1.2.1, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1.
- jemalloc(`LD_PRELOAD`, `MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`)을 썼습니다. 할당기만 바뀌고 결과에는 영향이 없습니다.
- 소요 시간: 2026-11-21 08:41 ~ 11-22 02:10 UTC, 약 17시간 30분(62,956초). epoch당 학습 938~1,134초(평균 1,041초), 검증은 회당 약 26~32초.
- pandas 3의 `ChainedAssignmentError` 경고가 로그에 나옵니다. 결측값이 없는 열의 `fillna`에서 나온 경고라 결과에 영향이 없습니다.
- 컨테이너 재시작 없이 한 번에 끝났습니다(시도 1회). 큐 로그는 [queue-I-s3.log.txt](queue-I-s3.log.txt)에 있습니다.

## 가중치

최적 체크포인트(`SASRec-Nov-21-2026_08-42-01.pth`, sha256은 manifest의 `checkpoint_sha256`)와 추천 원본(`topk.csv`, sha256은 `topk_csv_sha256`)은 이 컨테이너의 `runs/baby_products/`에만 있고 Git에 올리지 않았습니다(`not_uploaded`).
