# Session H 추가 seed · Baby Products repeat_add × SASRec (seed 2, 3)

seed 1 결과는 [../session_H/](../session_H/README.md)에 그대로 있고 이 폴더는 건드리지 않았습니다. 여기에는 seed 2, 3 두 run(repeat_add 5% × SASRec)을 추가했습니다. 두 run 모두 학습 → 최적 체크포인트 복원 → 사용자 150,777명 top-50 생성 → K=10/20/50 평가를 끝까지 마쳤고 종료 코드는 0입니다(`n_users_ranked` = `n_users_with_truth` = 150,777). 다른 shard·기법·백본, KuaiRand-Pure, uniform_augmentation, LLaRD, LLMRec은 실행하지 않았습니다.

## seed가 바꾸는 것
- **편집 seed와 백본 seed가 함께 바뀝니다.** `apply_methods.py --seed S --methods repeat_add`로 편집 46,976건(5%)을 새로 뽑고, 같은 S로 `run_backbone.py --seed S`를 학습합니다(C·E와 같은 방식). 편집 후 train은 986,505행이며 편집 train 해시는 seed마다 다릅니다([edited-train-sha256.json](edited-train-sha256.json)). **그래서 아래 표준편차에는 편집 무작위성과 학습 무작위성이 섞여 있어 둘을 분리해서 해석할 수 없습니다.**
- 데이터, 동결 코드·config, 예산(5%), 학습 조건(최대 300 epochs, eval_step=5, stopping_step=4, valid NDCG@20 기준 선택, 에폭·조기 종료 단축 없음)은 seed 1과 같습니다. 데이터는 공식 5-core leave-last-out(사용자 150,777명, 아이템 36,013개, 편집 전 train 939,529행)입니다.
- repeat_add는 이미 있는 (사용자, 아이템) 쌍을 같은 timestamp로 복제하므로(`n_duplicate_pairs_in_train` = 46,976) 고유 쌍 수는 939,529로 그대로이고 행만 986,505로 늘어납니다.
- 실행기는 seed 1을 만든 `run_experiments.py --shard H --seed S`입니다(수정하지 않음). 편집은 `runs/baby_products/interventions/repeat_add-s{S}`에서 읽습니다.

## 테스트 지표 (`summary_seeds.csv`, 전체 지표는 `metrics.csv`)

| seed | 최적 epoch (valid NDCG@20) | 조기 종료 | Recall@20 | NDCG@20 | Recall@50 | NDCG@50 | Coverage@20 | 학습 소요 |
|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | 24 (0.0251) | epoch 49 | 0.0566 | 0.0262 | 0.0952 | 0.0338 | 0.808 | 약 13시간 32분 (재시작 후) |
| 2 | 34 (0.0249) | epoch 59 | 0.0565 | 0.0262 | 0.0955 | 0.0339 | 0.846 | 15시간 00분 |
| 3 | 39 (0.0249) | epoch 64 | 0.0571 | 0.0264 | 0.0963 | 0.0341 | 0.861 | 16시간 59분 (마지막 시도) |
| 평균 ± 표준편차 | 32.3 ± 7.6 | | 0.0567 ± 0.0003 | 0.0263 ± 0.0001 | 0.0957 ± 0.0005 | 0.0339 ± 0.0002 | 0.838 ± 0.027 | |

표준편차는 표본 표준편차(n−1)입니다. seed 1은 `../session_H/metrics.csv`의 값이며, 이 폴더의 `metrics.csv`에도 비교하기 쉽게 같은 행을 복사해 두었습니다. 조기 종료는 마지막으로 학습한 epoch이고 최적 epoch 뒤로 5번 연속 검증 개선이 없어서 멈춘 것입니다. 첫 epoch train loss는 seed 1 3811.9718, seed 2 3811.9200, seed 3 3807.4739로 서로 다릅니다. seed 1과 2는 값이 매우 가깝지만 같지 않습니다.

## 읽을 때 주의
- **seed가 3개뿐이라서 표준편차는 대략적인 잡음 크기이지 신뢰구간이 아닙니다. 유의성 검정이 아닙니다.** seed 사이 지표 차이는 Recall@20 0.0565~0.0571, NDCG@20 0.0262~0.0264로 작지만, 이것만으로 "차이가 없다"고 말할 수는 없습니다.
- repeat_add는 같은 timestamp에서 이벤트를 복제하므로 SASRec이 쉽게 맞히는 다음 아이템 예측 신호를 늘립니다. 이 결과를 다른 추가 기법과 같은 잣대로 비교할 때는 이 점을 감안해야 하며, 복제가 시퀀스 모델 학습 신호 자체를 늘리는 효과(데이터 증강이라기보다 반복 가중)가 섞여 있습니다.
- Coverage@20은 seed 사이 차이가 상대적으로 큽니다(seed 1 0.808 → seed 3 0.861). 최적 epoch도 24 / 34 / 39로 seed마다 다릅니다.
- 모델 선택과 평가는 seed 1과 같고 test로 튜닝하지 않았습니다.

## 실행 기록·재시작
- 하드웨어: Intel Xeon vCPU 4개 @ 2.10GHz, RAM 15 GiB, GPU 없음, torch 2.15.0+cpu, 스레드 4. 학습은 전용 컨테이너에서 이 체인([run_chain_H.sh](run_chain_H.sh)) 하나만 돌렸고 다른 학습은 동시에 돌리지 않았습니다.
- 메모리 할당기: jemalloc(`LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2`, `MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`). seed 1과 같은 설정이며 결과는 바꾸지 않고 시간만 줄입니다.
- 실행 명령: `python -u experiments/baby_products/run_experiments.py --shard H --seed S --device cpu` (S=2, 3, 순차). 코드는 동결 코드(yunji@2749d9c)이고, 실행 시 저장소 HEAD는 `0a3a847`입니다.
- **seed 2:** 2026-11-19 07:31:22 UTC 시작, 22:31:09 UTC 완료(약 15시간). 재시작 없음. 최적 epoch 34, epoch 59에서 조기 종료.
- **seed 3:** 컨테이너 재시작으로 **두 번 끊겼고 세 번째 시도에서 완료**했습니다. 이어달리기를 지원하지 않아 매번 epoch 0부터 다시 학습했고 학습 조건은 줄이지 않았습니다.
  - 1차 시도: 2026-11-19 22:31:09 UTC 시작 → epoch 5까지 학습하고 중단(체크포인트 `SASRec-Nov-19-2026_22-32-05.pth`).
  - 2차 시도: 2026-11-20 00:04:49 UTC 시작 → epoch 58까지 학습하고 중단(체크포인트 `SASRec-Nov-20-2026_00-06-12.pth`).
  - 3차 시도(최종): 2026-11-20 14:40:19 UTC 시작 → 2026-11-21 07:39:06 UTC 완료(16시간 59분). 최적 epoch 39, epoch 64에서 조기 종료. 평가한 모델은 이 시도의 `SASRec-Nov-20-2026_14-42-03.pth`입니다.
  - 세 시도의 같은 epoch train loss가 소수점 4자리까지 일치했습니다. 1차와 3차는 epoch 0~5, 2차와 3차는 epoch 0~58 전부 같습니다(예: epoch 0 3807.4739, epoch 5 3371.3201, epoch 58 3127.4336). 재시작해도 같은 학습이 재현됩니다.
  - 로그는 이어붙여 쓰는 방식이라 [logs/repeat_add-5pct-SASRec-s3.log](logs/repeat_add-5pct-SASRec-s3.log)에 세 시도가 모두 들어 있고 `=== RESTART ... ===` 표시로 구분됩니다. 중단된 시도들의 epoch 기록은 지우지 않았습니다.
  - seed 3 전체 벽시계 시간은 2026-11-19 22:31 UTC부터 2026-11-21 07:39 UTC까지 약 33시간입니다.
- 학습 프로세스와 평가 프로세스의 종료 코드는 [training-status.json](training-status.json)에 있습니다. 로그: [logs/](logs/).

## 가중치·top-50
- **가중치는 Git에 올리지 않았습니다.** 체크포인트 해시와 로컬 경로만 [weights.json](weights.json)에 있고 모두 `external_upload_status: not_uploaded`입니다.
- top-50 목록과 데이터도 Git에 올리지 않았습니다. 필요하면 로컬 `runs/baby_products/runs/<run>/topk.csv`를 쓰고, 컨테이너가 정리되면 사라지므로 보관이 필요하면 알려 주세요.
