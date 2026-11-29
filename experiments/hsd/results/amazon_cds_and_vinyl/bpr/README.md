# CDS & Vinyl · HSD · BPR · seeds 1/2/3

세 BPR seed 모두 학습·추천 생성·최종 테스트 성공 및 최적 체크포인트 재내보내기 검증 후 계산했다. **n_seeds=3**, 표본 표준편차 **ddof=1**. HSD 정제 seed1의 동일한 train을 고정한 조건부 백본 seed 변동이다. 독립 HSD 정제 seed 세 개의 결과가 아니다.

| 백본 | seed 수 | Recall@20 평균 ± 표본 SD | NDCG@20 평균 ± 표본 SD | ARP@20 평균 ± 표본 SD | APLT@20 평균 ± 표본 SD | Gini@20 평균 ± 표본 SD | Coverage@20 평균 ± 표본 SD | Tail Recall@20 평균 ± 표본 SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BPR | 3 | 0.05529723 ± 0.00092750 | 0.02453093 ± 0.00024054 | 99.59064051 ± 1.16954159 | 0.15764703 ± 0.00192314 | 0.87414208 ± 0.00338562 | 0.71703405 ± 0.00726450 | 0.01460500 ± 0.00043925 |

metrics_by_seed.csv는 원본 최종 평가 CSV의 숫자 문자열을 보존한다. metrics_summary.csv는 K=10·20·50 전체 지표(꼬리 지원 수 포함)의 평균·표본 표준편차와 n_seeds=3을 50자리 Decimal 문맥으로 계산한다. 표만 8자리로 표시한다.

- [seed 1](seed_1/README.md): 학습123epochs, 최적epoch111, 검증0.0331
- [seed 2](seed_2/README.md): 학습111epochs, 최적epoch99, 검증0.0328
- [seed 3](seed_3/README.md): 학습116epochs, 최적epoch104, 검증0.0328

## 비교 가능성과 차이

데이터·원본 분할·item_stats·편집 train·학습 YAML·음성 샘플 방식·최대 epoch·조기 종료·검증 및 최종 평가·topk 설정·실행 코드·환경 버전이 동일하다. 편집 SHA-256은 `c75013c5858f2c9e9bba8d0259b4d20b734352a51442ed85dd1847e09cd0eb3f`이다. hsd_seed=1, backbone_seed=1/2/3을 분리한다.

seed1은 CPU 스레드4로 단독 실행했고 seed2·3은 스레드2씩 병렬 실행했다. 따라서 경과 시간을 직접 속도 비교하지 않으며 스레드 수에 따른 부동소수점 차이 가능성이 있다. 이는 별도의 학습 하이퍼파라미터 변경이 아니다. 세 실행 모두 승인된 eval_batch_size22,878,976을 사용했다.

A–L은 보관 형식 참고 대상이며 본 실험의 실제 프로토콜(eval_step1/stopping_step10)은 예시 session_A(eval_step5/stopping_step4)와 다르다. 학습 설정이 동일한 A–L 결과라고 가정한 비교는 하지 않는다.

HSD 정제 모델 가중치는 미제공/미확인이다. 실제 BPR 최적 가중치·추천·편집 train·재현 설정은 각 seed의 Release에 보관한다. 실행 소스 ZIP의 Git 커밋은 미확인이며 실제 파일 해시를 보관한다.
