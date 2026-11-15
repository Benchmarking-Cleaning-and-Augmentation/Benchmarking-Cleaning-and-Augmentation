# Pure 세션 D · 실행 전 준비 (repeat_add × BPR·LightGCN)

상태: **학습 시작 안 함.** L의 독립 검증 파일(`reviews/session_L.json`)이 없고 `protocol-lock.json`은 `ready=false`다. 개별 분할·평가기는 만들지 않았고, A의 공통 코드(`3c15350`)만 실행했다. 기존 Baby Products 작업·결과는 변경하지 않았다.

- 환경: 4 vCPU(Intel Xeon 2.1GHz), 15GiB RAM, GPU 없음, 디스크 여유 약 19GiB. 실행 중인 학습·큐 없음. 세션 B와 다른 독립 머신이다. 패키지 버전은 [environment.txt](environment.txt).
- 원본: 공식 archive MD5 `0820331067…`가 plan.json과 일치하고, 3개 로그의 SHA-256·행 수가 세션 B의 기록과 같다([preflight.json](preflight.json)).
- **공통 입력 재현:** A의 `prepare.py`(29초)와 `apply_methods.py`(32초)를 실행해 **코드·입력 서명이 lock과 일치**함을 확인했다. 6종 편집 파일의 SHA-256이 lock과 같다. repeat_add 편집은 `ff31155135e3…`다.
- dry-run: `--shard D`는 repeat_add × BPR, LightGCN 두 개. A~L 12개 shard 합집합은 중복 없는 18개다.

## 학습 전 막힌 점

1. **torch 빌드 불일치.** lock의 `packages`는 `torch 2.15.0+cpu`인데 이 머신은 PyPI의 `2.15.0`이다. `+cpu`는 `download.pytorch.org`에서만 받을 수 있고, 이 샌드박스에서 그 호스트는 403이었다. `protocol_lock verify`가 `packages` 불일치로 거부하므로 학습을 시작할 수 없다. 환경 설정에는 호스트가 이미 허용돼 있다고 나오지만, 재확인 요청은 자동 권한 검사에서 거부돼 다시 시도하지 않았다. 해결은 네트워크 허용을 점검하거나, A가 동일한 CPU 빌드를 허용하도록 lock을 갱신하는 것이다.
2. L 검증과 `ready=true`.

## repeat_add 검토 · 실제 반복 시청과 합성 복제

기록 근거: [repeat_add-edit-audit.json](repeat_add-edit-audit.json)(잠긴 편집 파일에서 직접 계산, `audit_repeat_add_edit.py`), [repeat_add-review.json](repeat_add-review.json)(원본 로그만 읽은 사전 검토, `review_repeat_add.py`).

편집은 학습 양성 N=488,927건 중 k=floor(0.05N)=**24,446건**을 `rng.choice(N, k, replace=True)`로 복제한다. 모든 열(타임스탬프·`tab`)은 원본 그대로이고 `event_id`만 `synthetic:repeat_add:s1:…`로 바뀐다. 복제 24,446건의 원본 이벤트를 seed 1로 재도출해 모든 열이 일치함을 확인했다.

| 구분 | 건수 | 비고 |
|---|---:|---|
| 원본 학습 양성 이벤트 | 488,927 | 편집 후에도 모두 보존 |
| 고유 (user, item) 쌍 | 483,563 | **편집 후에도 같다.** 새 쌍은 없다. |
| 자연 발생 추가 이벤트 (N − 쌍) | 5,364 | 이미 존재 |
| ├ 실제 반복 시청 (서로 다른 time_ms) | 2,485 | 쌍 2,426개. 간격 중앙값 약 6분 |
| ├ 같은 time_ms지만 다른 열 값 | 178 | |
| └ 전 열이 동일한 중복 행 | 2,701 | 로깅 중복 의심. 87% 이상이 인접 행 |
| **합성 복제 이벤트** | **24,446** | 서로 다른 원본 23,863건. 1회 23,291 / 2회 561 / 3회 11 |
| 복제의 원본 쌍이 이미 2건 이상 | 511 | 자연 반복 쌍에 한 번 더 얹은 경우 |
| 편집 후 2건 이상인 쌍 | 28,654 | 편집 전 5,291 |
| 편집 후 쌍당 이벤트 최대 | 9 | 편집 전과 같음 |

해석 때 지킬 점:

- repeat_add는 새 정보를 넣지 않고 기존 양성의 **가중치만 키운다.** 실제 반복 시청(2,485건)과 합성 복제(24,446건)는 `event_id` 접두어로만 구분되며, 합성 복제는 `tab`·타임스탬프를 원본에서 그대로 가져오므로 `tab=-1`인 다른 합성 방식과 다르다.
- **LightGCN 인접 행렬은 이진**(`sum_duplicates` 후 값을 1로)이라 복제가 그래프 전파에는 영향이 없다. 복제 이벤트는 학습 샘플 수(손실 가중)로만 반영된다. BPR은 이벤트마다 샘플이므로 복제가 곧 가중치다. 두 백본의 효과를 같은 메커니즘으로 설명하지 않는다.
- "자연 반복"에 로깅 중복 의심(전 열 동일 행)이 절반 가까이 섞여 있다. PROTOCOL은 자연 반복을 보존하라고 정했으므로 제거하지 않았고, 결과에서 위 구분을 함께 보고한다. 두 감사 파일의 "동일 행" 건수(2,701 / 2,872)는 비교한 열 집합이 달라서(원본 19열 vs 학습 파일 열) 다르다.
- 원본 `date`는 `time_ms`의 UTC+8 날짜와 99.2% 일치한다. 9,210행은 date가 다음 날이고 `hourmin=0`이다. 학습/검증 경계(20220417/18) 부근에서 date 분할과 `time_ms` 순서가 겹친다(train 날짜 행 1,335건이 첫 검증 이벤트보다 늦음). PROTOCOL r1대로 원본 date로 분할하고 이 사실을 보고한다.
- 학습 양성 중 `is_click=0`을 양성으로 쓴 입력은 0건이다. 편집 입력은 train-only 파일뿐이다.
