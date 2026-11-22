# 시도 1 · 컨테이너 재부팅으로 중단 (결과 아님)

세션 L의 최종 run `baseline-SASRec-s1`을 2026-11-16 04:07 UTC에 시작했다(lock `ready=true`, 코드 서명 830b9649…, jemalloc, CPU 4스레드). epoch 1–13까지 진행했고 마지막 epoch 기록은 05:42:51 UTC다. 그 뒤 컨테이너가 재부팅되어(10:15:55 UTC에 부팅) 프로세스가 사라졌다. 학습 코드에는 이어서 실행하는 기능이 없고 미완료 run은 처음부터 다시 시작한다. 그래서 이 시도의 값은 최종 결과로 쓰지 않는다.

- 검증 GAUC: epoch 5 0.5841440, epoch 10 0.5883564(최고점 갱신, 비개선 0회). epoch당 약 430–446초.
- 로그 원본은 [attempt1-interrupted.log.txt](attempt1-interrupted.log.txt)다. 저장소의 원래 로그는 04:38 UTC에 L이 `git rebase`로 파일을 지웠다 다시 만들면서 epoch 4에서 멈췄고, 프로세스가 열어 둔 삭제된 파일에서 복사해 이 로그를 만들었다.
- 새 시도는 위 파일들과 섞이지 않게 `baseline-SASRec-s1.log.txt`를 새로 만든다. 중단된 run 디렉터리는 runtime에 `baseline-SASRec-s1.attempt1-interrupted`로 보존했다.
