# 시도 2 · 컨테이너 중단으로 끊김 (결과 아님)

세션 L의 최종 run `baseline-SASRec-s1` 2차 시도를 2026-11-16 10:31 UTC에 시작했다(lock `ready=true`, 코드 서명 830b9649…, jemalloc, CPU 4스레드). epoch 1–29까지 진행했고 마지막 epoch 기록은 2026-11-16 14:22:52 UTC다. 그 뒤 컨테이너가 멈췄고 2026-11-18 05:25:34 UTC에 재부팅된 것을 확인했다. 학습 코드에는 이어서 하는 기능이 없어 처음부터 다시 시작한다. 이 시도의 값은 최종 결과로 쓰지 않는다.

- 검증 GAUC: epoch 5 0.584144, 10 0.588356, 15 0.588261(비개선 1), 20 0.589503, 25 0.590265(최고점, 비개선 0). epoch 30 검증은 하지 못했다. epoch당 약 485–525초.
- 시도 1과 같은 epoch(5, 10)의 손실과 GAUC가 소수점 끝자리까지 같았다. 다른 컨테이너에서도 학습이 재현된다.
- 로그 원본은 [attempt2-interrupted.log.txt](attempt2-interrupted.log.txt). 중단된 run 디렉터리는 runtime에 `baseline-SASRec-s1.attempt2-interrupted`로 보존했다.
- 시도 1 기록은 [attempt1-interrupted.md](attempt1-interrupted.md).
