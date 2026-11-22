# 시도 1 · 컨테이너 재부팅으로 중단 (결과 아님)

세션 L의 확장 실행 `baseline-SASRec-s2`(KuaiRand-Pure, lock 밖 seed 2)를 2026-11-18 13:58 UTC에 시작했다. epoch 1–76까지 진행했고 마지막 epoch 기록은 2026-11-19 00:02:45 UTC다. 컨테이너가 재부팅되어(00:09:10 UTC 부팅) 프로세스가 사라졌다. 이 실행기에는 이어서 하기가 없어 처음부터 다시 시작한다. 이 시도의 값은 결과로 쓰지 않는다.

- 검증 GAUC: epoch 5 0.584829, 10 0.586673, 15 0.587132, 20 0.588681, 25 0.589479, 30 0.589742, 35 0.591178, 40 0.588986, 45 0.590701, 50 0.590136, 55 0.590433, 60 **0.592488**(최고점), 65 0.591237, 70 0.591927, 75 0.591618(비개선 3회). 조기 종료까지 2번의 비개선이 남아 있었다(epoch 85).
- 로그 원본은 [attempt1-interrupted.log.txt](attempt1-interrupted.log.txt). 중단된 run 디렉터리는 runtime에 `baseline-SASRec-s2.attempt1-interrupted`로 보존했다.
- 이 중단 때문에 확장 실행기에 이어서 하기(`extension_L/resume_fit.py`)를 넣었다. 이어서 하기가 끊김 없는 학습과 비트 단위로 같다는 시험은 [verification/session_L/resume_equivalence.json](../../verification/session_L/resume_equivalence.json)에 있다.
