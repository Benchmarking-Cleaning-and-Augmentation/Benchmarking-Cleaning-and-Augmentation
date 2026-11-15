# Baby Products shard J 결과 전달

- 조건: coserec_insert (CoSeRec Insert만, sub_frac 0, direction add) × SASRec, seed 1, budget 5% (46,976 inserts, train 939,529 → 986,505)
- 실행 커밋: 0c5b7561c8a1848b2f004ed04792586dae1a9430 (브랜치 claude/modest-hawking-dls2tc, youngmin 15eee7f 기반)
- 하드웨어: CPU 4코어, RAM 15GB, GPU 없음 / Python 3.12, torch 2.15.0 (CPU), RecBole 1.2.1, pandas 3.1.1, numpy 2.5.4
- 메모리 할당기: jemalloc (LD_PRELOAD, MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1)
- 상태: completed, exit_code 0. 학습·top-50 추천 생성·평가 모두 성공
- 학습: epoch 34에서 조기 종료, best epoch 9 (valid NDCG@20 0.0267), epoch당 약 13.5~15분
- 이력: 첫 시도는 epoch 20 이후 컨테이너 재시작으로 중단(attempt1 로그). 동일 seed로 처음부터 재실행했고 loss·valid 값이 첫 시도와 동일하게 재현됨
- 참고: 로그의 pandas ChainedAssignmentError 경고는 결측값이 없는 fillna 호출이라 결과에 영향 없음

## Test 지표


| K | Recall | NDCG | ARP | Gini | Coverage | Tail Recall |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.0390 | 0.0217 | 895.37 | 0.9850 | 0.2678 | 0.0035 |
| 20 | 0.0589 | 0.0267 | 801.89 | 0.9806 | 0.3524 | 0.0056 |
| 50 | 0.1000 | 0.0348 | 666.96 | 0.9720 | 0.4849 | 0.0104 |

원본 CSV: coserec_insert-5pct-SASRec-s1.csv. topk.csv(150,777명 × 50 = 7,538,850행, 약 323MB)는 용량 때문에 Git에 넣지 않고 별도 전달합니다. 원본 SHA-256은 sha256.txt.
