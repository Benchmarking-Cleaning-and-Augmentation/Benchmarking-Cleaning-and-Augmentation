# Pure 세션 A · 최종 학습·평가 2/2 완료

baseline × BPR, LightGCN, seed 1 두 run만 순차 실행했다. L 검증 후 ready=true lock을 발행했고, 동일 코드·설정·데이터·편집 입력을 유지했다. 기존 Baby Products 실행기와 결과는 보존했다.

| 모델 | 학습 epoch | 최적 epoch | 검증 GAUC | 일반 테스트 GAUC | 무작위 테스트 GAUC | 총 시간 |
|---|---:|---:|---:|---:|---:|---:|
| BPR | 85 | 60 | 0.585676 | 0.575859 | 0.624636 | 4.5분 |
| LightGCN | 175 | 150 | 0.585540 | 0.573562 | 0.620043 | 102.1분 |

최적 체크포인트를 복원한 뒤 원본 이벤트별 점수 export, 일반·무작위 노출 평가, 전체 vocabulary top50 생성·평가를 완료했다. 일반 테스트는 270,957건, 무작위 테스트는 1,001,763건이며, 두 모델에서 같은 event hash와 지원 수를 확인했다. GAUC는 두 라벨이 모두 있는 사용자의 AUC를 이벤트 수로 가중한다. 두 평가 소스의 양성률·UI·아이템 분포가 다르므로 숫자 차이만으로 인과 효과를 주장하지 않는다.

[전체 지표](metrics.csv) · [요약](summary.csv) · [완료 검증](completion-check.json) · [상태](status.json) · [가중치 보관](weights.json) · [L 검증](../../reviews/session_L.json) · [고정 lock](../../protocol-lock.json)

원본 가중치·점수·top50은 runtime에 보존했다. 모델별 체크포인트 패키지는 로컬 보관이며 업로드 상태는 not_uploaded다. Git에는 작은 지표·manifest·로그·환경·보관 SHA만 올렸다. [smoke](../smoke_A/README.md)는 최종 결과에 포함하지 않았다. 단일 seed 결과다.
