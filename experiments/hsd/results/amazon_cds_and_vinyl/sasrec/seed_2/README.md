# CDS & Vinyl · HSD · SASRec · seed 2

현재 상태: **hsd_training**. 이 채팅에서 최종 테스트 결과가 아직 확인되지 않았으므로 완료 지표·최적 가중치·Release를 게시하지 않는다.

HSD 정제 seed와 SASRec 학습 seed는 모두 2이다. seed 1 정제 결과를 재표기해 사용하지 않는다. 설정은 삭제율5%, CPU, config/sasrec.yaml, 최대300epochs, stopping_step10, 학습배치2048/평가배치4096, Top-50, 최종K10/20/50이다. 실제 삭제 건수는 정제 완료 후 검증한다.

재개는 기존 환경에서 `/workspace/experiment/venv/bin/python /workspace/experiment/seeds23/coordinator.py`를 사용한다. 큐의 중복 실행 방지와 시드별 checkpoint 복원을 유지한다. 자동 감시는 매시간 실행한다.
