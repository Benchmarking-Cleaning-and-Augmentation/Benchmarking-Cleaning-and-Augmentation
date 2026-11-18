# Pure 세션 D · repeat_add × BPR·LightGCN, seed 1–3 요약

**seed 1은 `protocol-lock.json` 범위(L 검증)이고, seed 2·3은 lock 밖의 seed 확장이다(L 미검증).** 확장은 `seed_extension/run_seed_extension.py`로 돌렸다. 잠긴 코드를 복사해 seed 관련 5줄만 바꾼 포크이며, 같은 포크로 seed 1을 돌린 결과가 잠긴 seed-1 run과 같음을 확인했다([equivalence.json](../extension_D_seed1_equivalence/equivalence.json): 편집 6종 해시·에포크별 손실/GAUC·최적 epoch·지표·점수 파일 내용 일치). 가중치와 원시 점수는 `not_uploaded`(이 컨테이너에만 있음).

원 데이터는 [session_D](../session_D/)(seed 1), [extension_D_seed2](../extension_D_seed2/), [extension_D_seed3](../extension_D_seed3/)에 있고 수치는 [summary.json](summary.json)이다. 6개 run 모두 학습·점수 생성·평가가 성공해 `completed`다.

## 테스트 사용자 가중 AUC (GAUC)

| 백본 | 평가 소스 | seed 1 | seed 2 | seed 3 | 범위 |
|---|---|---:|---:|---:|---|
| BPR | standard_test | 0.5759 | 0.5757 | 0.5760 | 0.0003 |
| BPR | random_test | 0.6243 | 0.6245 | 0.6249 | 0.0006 |
| LightGCN | standard_test | 0.5745 | 0.5725 | 0.5724 | 0.0021 |
| LightGCN | random_test | 0.6193 | 0.6096 | 0.6149 | 0.0097 |

검증(모델 선택) GAUC는 BPR 0.5844 / 0.5878 / 0.5874, LightGCN 0.5866 / 0.5784 / 0.5787이다. 최적 epoch는 BPR 65 / 80 / 70, LightGCN 155 / 10 / 15다.

## 해석할 때 지킬 점

- **LightGCN은 seed 사이 학습 길이가 크게 다르다.** seed 1은 epoch 155에서 최고점이 나와 180 epochs까지 돌았고, seed 2·3은 epoch 10·15에서 최고점이 나온 뒤 개선이 5번 연속 없어 35·40 epochs에서 멈췄다. 같은 pure-v1 규칙(엄격한 개선만 인정, 5회 연속 비개선 시 종료)의 결과이며, 이 규칙은 검증 GAUC가 초반에 정점을 찍는 seed를 일찍 멈춘다. seed 1의 LightGCN random_test GAUC가 높은 것은 더 오래 학습한 영향과 seed 영향이 섞여 있어 분리할 수 없다.
- 편집(복제할 이벤트 선택)과 학습 초기값이 **같은 seed로 함께 바뀐다.** 두 효과를 따로 추정할 수 없다. 같은 seed의 BPR과 LightGCN은 같은 편집 train을 쓴다(해시 일치).
- seed가 3개뿐이라 **유의성을 주장하지 않는다.** 범위(최소–최대)만 보고한다.
- 다른 기법·세션과 비교할 때는 **같은 seed끼리** 짝지어야 한다. 편집 train 해시가 seed마다 다르다(seed 1 `ff3115…`, seed 2 `4e2826…`, seed 3 `7eb2f9…`).
- standard_test와 random_test는 사용자·시점·양성률이 달라 숫자를 직접 비교하지 않는다. 지원 수는 summary.json의 `support`에 있다.
- repeat_add의 구성(합성 복제 24,446건, 실제 반복 시청과 로깅 중복 구분)은 seed 1 기준으로 [preflight/session_D](../../preflight/session_D/README.md)에 기록했다. seed 2·3의 복제 원본 이벤트별 감사는 하지 않았다(감사 스크립트가 seed 1의 추출을 재도출하도록 고정돼 있음). seed 2·3의 편집은 예산·추가 수가 같고(24,446) 매니페스트에 기록돼 있다.
- LightGCN의 인접 행렬은 이진이라 복제 이벤트는 그래프 전파에는 영향이 없고 학습 샘플 수로만 반영된다. BPR은 복제가 곧 가중치다.
