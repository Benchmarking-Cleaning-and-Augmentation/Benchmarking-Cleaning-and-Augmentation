# Pure 세션 A · L 검증 통과 / 최종 baseline 큐

공통 구현과 실데이터 smoke를 마쳤고 L의 독립 검증이 통과했다. 검증된 실행 코드 `86fe0d8ff6bb2a8f3350d7bfcb521f537315a59a`와 원본·분할·vocabulary·6종 편집 입력 해시를 대조해 **protocol-lock ready=true를 발행**했다. [L 인계](../../verification/session_L/HANDOFF_TO_A.md), [발행 lock](../../protocol-lock.json), [실행 상태](status.json)를 참고한다.

최종 담당은 baseline × BPR, LightGCN, seed 1 총 두 run이며 한 머신에서 순차 실행한다. 최대 300 epoch, 5 epoch마다 일반 검증 GAUC로 선택, 5회 연속 비개선 시 종료한다. checkpoint 복원·노출 점수 export·두 테스트 평가까지 성공해야 completed다. 실제 진행 상황은 status와 모델별 manifest/log에 기록한다.

[smoke 근거](../smoke_A/README.md)는 최종 결과와 분리한다. 기존 Baby Products 코드·결과는 보존한다. 원본 데이터·가중치·점수는 runtime에 보존하며 가중치 공유 상태는 업로드 확인 전 `not_uploaded`다.
