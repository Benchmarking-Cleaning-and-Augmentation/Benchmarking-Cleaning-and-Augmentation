# baseline SASRec seed 3 · 첫 시도 중단 기록

- 첫 시도는 2026-11-19 17:41:46 UTC에 시작해, 컨테이너 재시작(2026-11-20 00:00~00:05 UTC 무렵)으로 epoch 28(0부터 센 epoch 번호의 훈련 로그 마지막 줄 2026-11-20 00:00 UTC)에서 죽었습니다. 학습 프로세스가 사라졌고 결과 CSV는 만들어지지 않았습니다.
- 그때까지의 검증 NDCG@20은 epoch 4 0.0239, 9 0.0267, 14 0.0267, 19 0.0268, 24 0.0266입니다. 이 값은 최종 결과에 쓰지 않습니다.
- RecBole 학습에는 이어서 하기가 없어, 같은 명령으로 처음부터 다시 실행했습니다(2026-11-20 00:05 UTC 시작). 설정은 줄이지 않았습니다.
- 중단된 run 디렉터리(체크포인트 포함)는 `runs/baby_products/runs/baseline-0-SASRec-s3.attempt1-interrupted/`에 보관했고 커밋하지 않았습니다. 로그는 이 폴더의 `*.attempt1-interrupted.log.txt`에 있습니다.

## 두 번째 시도도 중단 (2026-11-20 00:05 → 약 00:50 UTC)

- 두 번째 시도(2026-11-20 00:05:19 UTC 시작)는 컨테이너가 다시 재시작되면서 epoch 2에서 죽었습니다. 검증값은 아직 기록되지 않았습니다.
- 중단된 run 디렉터리는 `runs/baby_products/runs/baseline-0-SASRec-s3.attempt2-interrupted/`에 보관했고, 로그는 이 폴더의 `*.attempt2-interrupted.log.txt`에 있습니다.
- 세 번째 시도를 같은 명령으로 처음부터 시작했습니다(약 01:00 UTC).

## 세 번째 시도도 중단 (2026-11-20 00:59 → 약 03:52 UTC)

- 세 번째 시도(00:59:13 UTC 시작)는 컨테이너 재시작으로 epoch 11에서 죽었습니다. 그때까지 검증 NDCG@20은 epoch 4 0.0239, epoch 9 0.0267입니다. 이 값은 최종 결과에 쓰지 않습니다.
- 같은 seed라 epoch별 train loss가 첫 시도와 소수점 넷째 자리까지 같았습니다(예: epoch 3 3353.7445, epoch 7 3243.0092).
- 중단된 run 디렉터리는 `runs/baby_products/runs/baseline-0-SASRec-s3.attempt3-interrupted/`에 보관했고, 로그는 이 폴더의 `*.attempt3-interrupted.log.txt`에 있습니다.
- 네 번째 시도를 같은 명령으로 처음부터 시작했습니다(약 03:55 UTC).

## 네 번째 시도도 중단 (2026-11-20 03:52 → 약 07:45 UTC)

- 네 번째 시도(03:52:42 UTC 시작)는 컨테이너 재시작으로 epoch 16에서 죽었습니다. 그때까지 검증 NDCG@20은 epoch 4 0.0239, 9 0.0267, 14 0.0267입니다. 최종 결과에는 쓰지 않습니다.
- 중단된 run 디렉터리는 `runs/baby_products/runs/baseline-0-SASRec-s3.attempt4-interrupted/`에 보관했고, 로그는 이 폴더의 `*.attempt4-interrupted.log.txt`에 있습니다.
- 다섯 번째 시도를 같은 명령으로 처음부터 시작했습니다(약 07:50 UTC).
- 지금까지 중단 지점은 epoch 28, 2, 11, 16입니다. seed 2는 이 설정으로 60 epoch(약 13시간)가 걸렸으므로, 컨테이너 재시작이 이 간격으로 계속되면 한 번에 끝까지 가지 못할 수 있습니다.

## 결과: 다섯 번째 시도가 완료됨 (2026-11-20 07:45 → 2026-11-21 02:01 UTC)

다섯 번째 시도가 학습, 최적 체크포인트 복원(epoch 54), 추천 생성, 평가를 모두 마치고 `completed`(exit 0)가 됐습니다. 80 epoch를 학습했고 약 18.3시간이 걸렸습니다. 최종 결과는 이 시도의 `baseline-0-SASRec-s3.csv`입니다. 앞선 네 번의 중단 시도(`status.json`의 `interrupted_attempts`)는 결과에 쓰지 않았습니다.
