# B · Pure random_drop BPR · 3-seed 결과

학습·최적 체크포인트 복원·일반/무작위 노출 점수 생성·평가를 seed 1·2·3 모두 완료했다. 모델 학습 RNG만 다르고 편집 seed=1 입력은 고정이다. LightGCN·SASRec·Baby는 이 큐에서 실행하지 않았다.

| 학습 seed | 최적 epoch | 검증 GAUC | 일반 테스트 GAUC | 무작위 테스트 GAUC |
|---|---:|---:|---:|---:|
| 1 | 65 | 0.584464 | 0.574899 | 0.623104 |
| 2 | 85 | 0.585200 | 0.574557 | 0.623631 |
| 3 | 50 | 0.587215 | 0.575225 | 0.623698 |

[정밀 수치](summary-seeds.csv), [완료·해시 점검](completion-check.json), [가중치 보관 상태](weights.json). seed 1 상세는 [session_B](../session_B/), seed 2·3 상세는 이 디렉터리에 있다.

- standard_valid GAUC: 평균 0.585626, 표본 표준편차 0.001424, n=3.
- standard_test GAUC: 평균 0.574893, 표본 표준편차 0.000334, n=3.
- random_test GAUC: 평균 0.623477, 표본 표준편차 0.000326, n=3.

같은 데이터에서 학습 RNG만 바꾼 반복이므로 편집 표본 변화·도메인 일반화의 불확실성까지 포함한 결과는 아니다. 원래 공통 L 검증과 같게 모델·학습·평가 코드를 사용했다. 사용자 지시에 따라 B가 쓰지 않는 CoSeRec 편집의 재현 불일치는 실행을 막는 조건에서 제외하고, B의 실제 전체 데이터·split·mapping·random_drop 입력과 공통 코드·패키지는 엄격히 대조했다. 각 manifest의 verification_scope와 ignored_unrelated_edit_mismatches를 참조한다.

가중치·원본 노출 점수·top50은 로컬 runtime에 보존하며 이 결과 커밋에서 외부 업로드 완료를 주장하지 않는다.
