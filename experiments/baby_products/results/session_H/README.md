# Session H · Baby Products repeat_add SASRec 최종 결과

담당 repeat_add SASRec 한 run이 학습, 최적 체크포인트 복원, 사용자 150,777명의 top-50 추천 생성, K=10/20/50 평가까지 모두 성공했습니다(exit 0). 실패 로그는 없습니다. repeat_add BPR·LightGCN은 세션 D 담당이라 이 세션에서 학습하지 않았습니다.

## 테스트 지표

| K | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.038375 | 0.021597 | 705.867715 | 0.097476 | 0.930743 | 0.723961 | 0.006522 |
| 20 | 0.056633 | 0.026185 | 654.012681 | 0.089719 | 0.929674 | 0.808347 | 0.009037 |
| 50 | 0.095240 | 0.033787 | 571.812781 | 0.086934 | 0.923874 | 0.895010 | 0.015671 |

반올림하지 않은 전체 지표는 [metrics.csv](metrics.csv)에 있습니다. 위 표는 테스트 성능이고, 아래 검증 성능과는 다른 값입니다.

| 학습한 epoch 수 | 최적 epoch (0부터 시작) | 최적 valid NDCG@20 | 전체 소요 |
|---:|---:|---:|---|
| 50 | 24 | 0.0251 | 약 13시간 32분 (재시작 후) |

검증 NDCG@20 경과는 다음과 같습니다. 검증은 5 epoch마다 했고, 굵은 값이 최적입니다.

| epoch | 4 | 9 | 14 | 19 | 24 | 29 | 34 | 39 | 44 | 49 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| valid NDCG@20 | 0.0241 | 0.0247 | 0.0248 | 0.0249 | **0.0251** | 0.0250 | 0.0250 | 0.0248 | 0.0250 | 0.0247 |

- 개선이 없는 검증이 `stopping_step+1` = 5번 연속 나온 뒤 epoch 49에서 조기 종료됐습니다.
- 평가 완료 시각은 2026-11-15 11:05경(한국 시간)입니다.
- 소요 시간에는 데이터 로딩, 학습, 검증, 추천 생성, 평가가 모두 들어 있습니다.

## 학습 속도와 메모리 할당기

- **첫 시도:** glibc malloc으로 시작했는데 epoch 0에 1,642초가 걸렸습니다.
  - 10초마다 page fault가 약 239만 번 났고, sys 시간이 9초(user 20초)였습니다.
  - 원인은 CE 손실 때문에 배치마다 상품 36,013개 전체에 대한 logits와 gradient가 새로 할당되는 것입니다.
- **재시작:** 작업 K가 공유한 설정에 따라 epoch 0만 끝난 시점(체크포인트 없음)에 큐를 멈췄습니다. 그리고 아래 설정으로 2026-11-14 21:33(한국 시간)에 다시 시작했습니다.
  - `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2`
  - `MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`
- **재시작 후:**
  - page fault는 0, sys 시간도 0초(user 29초)가 됐습니다.
  - epoch당 약 890~1,080초가 걸렸고, RSS는 약 5.5GB였습니다.
  - 학습 명령, 설정, 데이터는 바꾸지 않았습니다. epoch 0의 train loss는 두 시도 모두 3811.9718로 같았습니다.
- **로그:** 덮어쓰지 않았습니다. `=== RESTART ... ===` 표시를 남기고 이어서 기록했습니다. [training-status.json](training-status.json)에 이 경위가 `note`로 남아 있으며, `started`는 재시작 시각입니다.

## 데이터·학습 조건과 출처

- **데이터:** Amazon Reviews 2023 `Baby_Products`, 공식 5-core leave-last-out 분할입니다.
  - 사용자 150,777명, 상품 36,013개
  - train 939,529건 / valid 150,777건 / test 150,777건
  - [data-sha256.json](data-sha256.json)의 해시 다섯 개(train, valid, test, item_stats, meta)는 이 머신에서 다시 계산한 값으로, 세션 D와 모두 같습니다.
- **repeat_add 편집:**
  - 예산 46,976건을 모두 사용해 train이 986,505건이 됐습니다.
  - 편집은 전부 기존 (사용자, 상품) 쌍을 복제한 것입니다.
  - 편집 소스는 `yunji` 커밋 `2749d9c4`입니다.
  - 편집된 train의 해시는 [edited-train-sha256.json](edited-train-sha256.json)에 있고, 세션 D와 같습니다. 그래서 D의 BPR·LightGCN과 같은 입력으로 학습한 결과입니다.
- **학습 설정:**
  - seed 1, 최대 300 epochs, eval_step=5, stopping_step=4
  - valid NDCG@20이 가장 높은 모델을 골랐습니다.
  - SASRec은 `loss_type: CE`, hidden_size 64, n_layers 2, MAX_ITEM_LIST_LENGTH 50, train_batch_size 2048입니다.
  - 나머지 하이퍼파라미터는 동결된 config를 그대로 썼습니다.
- **환경:**
  - CPU 4코어(Intel Xeon @ 2.10GHz, 클라우드 컨테이너), 메모리 15GiB, GPU 없음(`--device cpu`)
  - Python 3.12.3, PyTorch 2.15.0(PyPI 빌드, CUDA 미사용), RecBole 1.2.1, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1
- **경고:** pandas 3의 Copy-on-Write 경고(`ChainedAssignmentError`, RecBole `fillna(inplace=True)`)가 출력됐습니다. 결측 셀과 빈 시퀀스가 0개라서 결과에는 영향이 없습니다.
- **학습 코드:** `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 동결된 코드로 학습했습니다.
- **세션 G의 `sequences.py` 수정과의 관계:** 이 run은 수정 전 동결 코드를 그대로 썼습니다. 그 문제는 train 이력이 전부 지워진 사용자에게만 생기는데, repeat_add는 상호작용을 추가만 하므로 해당하지 않습니다. 실제로 test 시퀀스 150,777개가 모두 만들어졌고 150,777명 전원이 평가됐습니다(`n_users_ranked`).
- **실행 기록:** 큐는 `youngmin` `7d2c594`에서 `--shard H --device cpu`로 시작했습니다.
- **함께 보관한 파일:** [manifests/](manifests/), [logs/](logs/), [training-status.json](training-status.json), [data-meta.json](data-meta.json)

## 가중치 보관

- **원본 체크포인트:** `SASRec-Nov-14-2026_12-34-16.pth`, 28,948,631 bytes, epoch 24에서 저장했습니다. 파일명, 크기, SHA-256은 [weights.json](weights.json)에 있습니다.
- **외부 보관용 패키지:** [WEIGHTS_HANDOFF.md](../../WEIGHTS_HANDOFF.md)의 규칙대로 `repeat-add-sasrec.tar.gz`를 만들었습니다. 크기와 SHA-256은 [archive.json](archive.json)에 있습니다.
- **패키지 내용:**
  - 가중치 `weights/repeat-add-sasrec.pth` (원본과 SHA-256 동일)
  - 같은 train/valid/test, item_stats, meta와 `train_edited.csv`
  - 실제로 사용한 코드와 config, `pip freeze`
  - 지표, manifest, 로그
  - 모든 파일의 SHA-256을 적은 `MANIFEST.json`
- **제외한 것:** top-50 원본 CSV(323MB)는 패키지와 Git 모두에서 뺐습니다. SHA-256은 `303a7a4bf508a7187bc6a1df8ac3cfff2582361cf788179a174adf5cb5e4a026`입니다.
- 체크포인트는 학습 때의 ID 매핑을 재현할 수 있도록 같은 데이터, 같은 코드와 함께 써야 합니다. 신뢰할 수 있는 출처의 파일만 로드하세요.

**Google Drive에 업로드했습니다.** 폴더는 [baby-products-repeat-add-shard-H-checkpoints](https://drive.google.com/drive/folders/10p2CG5pmA9z8sVJig0jsB8cGgo1cJ3KH)입니다.

- **분할:** Drive 커넥터의 호출당 크기 제한(약 3MB) 때문에 3,000,000 bytes 조각 24개(`part00`~`part23`)로 나눠 올렸습니다.
- **복원:** `cat repeat-add-sasrec.tar.gz.part[0-9][0-9] > repeat-add-sasrec.tar.gz`로 합친 뒤 `sha256sum -c repeat-add-sasrec.tar.gz.sha256`으로 확인합니다. `part*`로 쓰면 체크섬 파일까지 붙어 버리니 주의하세요. 폴더의 `RESTORE.md`에 같은 내용이 있습니다.
- **체크섬 파일:** 조각별 체크섬은 `repeat-add-sasrec.tar.gz.parts-3MB.sha256`에 있습니다. `repeat-add-sasrec.tar.gz.parts.sha256`은 업로드에 실패한 9MB 분할의 체크섬이라 쓰지 않습니다.
- **검증:** 조각마다 SHA-256으로 고정한 로컬 파일을 올렸고, Drive가 알려 준 크기의 합이 패키지 크기(71,162,950 bytes)와 같습니다. 조각을 다시 내려받아 내용을 대조하지는 않았습니다.
