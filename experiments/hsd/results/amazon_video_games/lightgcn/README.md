# Video Games · HSD · LightGCN · 학습 seed 1/2/3

세 seed의 학습·Top-50 추천 생성·최종 테스트 K=10·20·50 평가 성공과 최적 checkpoint 연결을 확인했다. `n_seeds=3`이며 표준편차는 표본 표준편차(ddof=1)다.

| 백본 | n_seeds | Recall@20 평균 ± 표본 SD | NDCG@20 평균 ± 표본 SD | ARP@20 평균 ± 표본 SD | APLT@20 평균 ± 표본 SD | Gini@20 평균 ± 표본 SD | Coverage@20 평균 ± 표본 SD | Tail Recall@20 평균 ± 표본 SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGCN | 3 | 0.07971902 ± 0.00060532 | 0.03525484 ± 0.00037571 | 305.38857682 ± 8.71794926 | 0.07156807 ± 0.00482468 | 0.91628105 ± 0.00632767 | 0.61078140 ± 0.02800115 | 0.01282718 ± 0.00061760 |


- [seed 1](seed_1/README.md) · [seed 2](seed_2/README.md) · [seed 3](seed_3/README.md)
- [원본 숫자를 보존한 seed별 전체 지표](metrics_by_seed.csv)
- [K=10·20·50 평균·표본 SD](metrics_summary.csv)
- [입력 데이터·설정 비교](comparability.json)

A–L의 seed별 README·metrics·해시·JSON 배열 weights·로그 보관 형식을 참고했다. 이 경로는 사용자가 요청한 HSD 전용 `<dataset>/<backbone>/seed_<seed>` 구조를 따른다.

정제 seed는 모두 **1**이다. 요청에 따라 동일한 첨부 HSD 삭제 결과를 고정하고 LightGCN seed만 1·2·3으로 바꿨다. 편집 train SHA-256은 `4b4af59271a24bf022478c2796f118d02bd3b2ff5a4b2f81e8d77cfc68fdb7c6`이며 매 seed에서 실제 31,253개(625,062 → 593,809행)를 삭제했다. 평균·SD는 이 고정 정제 데이터에 조건부인 **백본 학습 seed 변동성**이며, HSD 정제 모델을 세 번 독립 학습한 결과가 아니다.

원본 train·valid·test·item_stats, 편집 train, 모델·평가·추천 생성 설정이 동일함을 확인했다. checkpoint 설정 차이는 seed와 run별 경로뿐이다. seed 1의 최종 평가 대기 및 seed 3의 실패한 첫 시도는 각 README에 별도 설명했고, 실패·중간 지표는 집계하지 않았다.

metrics_by_seed.csv는 원래 CSV 숫자 문자열을 보존하며, 요약은 50자리 Decimal 문맥으로 계산했다. 표만 8자리로 표시한다. HSD 정제 모델 가중치는 첨부되지 않아 미확인이며, 실제 추천에 사용한 LightGCN 최적 가중치는 seed별 Release에서 제공한다.

이 채팅에서 검증 가능한 조건은 Video Games × LightGCN의 세 seed다. ML-1M, 다른 백본, CDS & Vinyl 조건의 완료·실행 상태는 이 채팅의 원본 CSV·manifest·로그·checkpoint로 확인할 수 없어 이 집계에 포함하지 않았다. 기존 A–L 폴더나 다른 실험 결과는 변경하지 않는다.
