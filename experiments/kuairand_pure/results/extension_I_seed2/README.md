# Pure 세션 I · random_add × SASRec 추가 seed 2 (pure-v1 lock 밖의 확장)

**이 결과는 18개 locked run이 아니며 seed 1 결과와 한 표에 섞지 않는다.** 같은 ready lock과 locked 코드·config를 쓰고 **학습 seed만 2로** 바꿨다. 편집은 locked seed-1 random_add 편집 그대로다(sha256 `7c05caf8f39f37a3…`, lock과 일치, 합성 24,446건). 이 runner는 [extension_I/run_seed.py](../../extension_I/run_seed.py)다. seed 3개의 결과로 통계적 유의성을 주장하지 않는다.

상태: **completed.** 학습·최적 체크포인트 복원·점수 생성·평가가 모두 성공했고 종료 코드는 0이다. 최적 epoch **55**(valid GAUC **0.59171**), 연속 비개선 5회로 epoch 80에서 조기 종료했다.

| 평가 소스 | 이벤트 | 양성 | 사용자 | pooled AUC | GAUC | macro AUC |
|---|---:|---:|---:|---:|---:|---:|
| standard_valid | 81,957 | 37,153 | 17,859 | 0.61859 | 0.59171 | 0.59078 |
| standard_test | 270,957 | 121,504 | 22,878 | 0.60894 | 0.58323 | 0.58495 |
| random_test | 1,001,763 | 179,952 | 23,655 | 0.58166 | 0.61526 | 0.61522 |

## seed 1과 비교 (한 표의 순위가 아니라 seed 간 변동을 보기 위한 참고)

| 지표(GAUC) | seed 1 | seed 2 |
|---|---:|---:|
| standard_valid | 0.59088 | 0.59171 |
| standard_test | 0.58068 | 0.58323 |
| random_test | 0.61742 | 0.61526 |

최적 epoch도 seed 1은 25, seed 2는 55로 달랐다. 이 차이를 포함해 seed에 따른 변동은 단일 쌍으로 판단할 수 없다.

## 이어하기 가능한 학습과 재현성

첫 시도(일반 학습)는 컨테이너 재시작으로 epoch 77에서 중단됐고 재개 상태가 없어서 epoch 1부터 다시 했다. 이후 시도는 L이 검증한 이어하기 가능한 학습(`resume_fit.fit_resumable`, 원래 학습과 비트 단위로 같음)을 썼다. 이 시도가 끝까지 중단 없이 돌아서 이어하기가 실제로 쓰이지는 않았다(`resume_events` 없음). 중단된 첫 시도의 epoch 1–77의 loss와 검증 GAUC가 최종 시도와 **소수점 아래까지 모두 같았다**(첫 시도 기록: [random_add-SASRec-s2.attempt1-container-restart.epochs.csv](random_add-SASRec-s2.attempt1-container-restart.epochs.csv)).

완료 줄에는 `seed=1`이 찍히는데 실행기가 메모리 안의 값을 출력하는 것이다. 저장된 manifest, resolved_config, metrics의 seed는 모두 2다.

## 가중치 보관

**`not_uploaded`.** 가중치와 점수·top-50 내보내기는 이 컨테이너의 런타임에만 있고 외부로 올리지 않았다. 컨테이너가 재시작·회수되면 사라진다. 크기와 SHA-256은 [weights.json](weights.json)에 있다.
