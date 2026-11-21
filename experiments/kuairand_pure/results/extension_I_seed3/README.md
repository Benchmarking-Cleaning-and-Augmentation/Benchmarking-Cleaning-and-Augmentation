# Pure 세션 I · random_add × SASRec 추가 seed 3 (pure-v1 lock 밖의 확장)

**이 결과는 18개 locked run이 아니며 seed 1·2 결과와 한 표에 섞지 않는다.** 같은 ready lock과 locked 코드·config를 쓰고 **학습 seed만 3으로** 바꿨다. 편집은 locked seed-1 random_add 편집 그대로다(sha256 `7c05caf8…`, lock과 일치, 합성 24,446건). 이 runner는 [extension_I/run_seed.py](../../extension_I/run_seed.py)다. seed 3개의 결과로 통계적 유의성을 주장하지 않는다.

상태: **completed.** 학습·최적 체크포인트 복원·점수 생성·평가가 모두 성공했고 종료 코드는 0이다. 최적 epoch **60**(valid GAUC **0.59120**), 연속 비개선 5회로 epoch 85에서 조기 종료했다(학습 epoch 85개).

| 평가 소스 | 이벤트 | 양성 | 사용자 | pooled AUC | GAUC | macro AUC |
|---|---:|---:|---:|---:|---:|---:|
| standard_valid | 81,957 | 37,153 | 17,859 | 0.61755 | 0.59120 | 0.59025 |
| standard_test | 270,957 | 121,504 | 22,878 | 0.60815 | 0.58209 | 0.58352 |
| random_test | 1,001,763 | 179,952 | 23,655 | 0.58208 | 0.61490 | 0.61505 |

## seed 1, 2, 3 비교 (순위가 아니라 seed 간 변동을 보기 위한 참고)

| 지표(GAUC) | seed 1 | seed 2 | seed 3 |
|---|---:|---:|---:|
| standard_valid | 0.59088 | 0.59171 | 0.59120 |
| standard_test | 0.58068 | 0.58323 | 0.58209 |
| random_test | 0.61742 | 0.61526 | 0.61490 |
| 최적 epoch | 25 | 55 | 60 |

세 seed의 최적 epoch가 크게 다르다. seed 1은 25에서 갱신이 멈췄고 seed 2·3은 55–60까지 갱신됐다. 이 차이를 포함한 seed 변동은 세 개의 값으로 판단할 수 없다.

## 중단과 이어하기 (이번에 처음 실제로 사용)

컨테이너가 재시작되어 학습이 epoch 83까지 마친 시점에서 중단됐다. L이 검증한 이어하기 가능한 학습(`resume_fit.fit_resumable`, 원래 학습과 비트 단위로 같음)으로 `resume.pt`에서 이어 갔다. 로그에 `{"resumed_after_epoch": 83}`가, [resume_events.jsonl](random_add-SASRec-s3.resume_events.jsonl)에 같은 기록이 있다. 학습은 epoch 84부터 이어졌고 epoch 85에서 조기 종료했다. 이어하기 전후 구간의 학습 곡선은 이어하기 지점에서 끊기지 않고 연속이다. 이어하기 구간이 짧아(epoch 84–85) 이어한 결과가 처음부터 한 번에 돈 결과와 같다는 것을 이 run만으로 확인하지는 못했고, 같은 보장은 L의 검증에 의존한다.

manifest의 `elapsed_seconds`(약 916초)는 **이어하기 이후 구간만** 잰 값이다. 전체 학습 시간은 [epochs.csv](random_add-SASRec-s3.epochs.csv)의 `train_seconds` 합으로 약 12.3시간이다(검증·평가 시간 제외).

완료 줄에는 `seed=1`이 찍히는데 실행기가 메모리 안의 값을 출력하는 것이다. 저장된 manifest, resolved_config, metrics의 seed는 모두 3이다.

## 가중치 보관

**`not_uploaded`.** 가중치와 점수·top-50 내보내기는 이 컨테이너의 런타임에만 있고 외부로 올리지 않았다. 컨테이너가 재시작·회수되면 사라진다. 크기와 SHA-256은 [weights.json](weights.json)에 있다.
