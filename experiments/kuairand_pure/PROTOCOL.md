# KuaiRand-Pure · 공통 실험 규칙 pure-v1

이 문서는 이번 연구가 정한 새 프로토콜이다. KuaiRand 공식 논문의 유일한 평가 방식 또는 이미 구현·검증된 실행기로 표현하지 않는다. A가 구현하고 L이 확인한 뒤 lock을 발행한다. 파일/라벨/날짜 검사에서 가정이 맞지 않으면 학습 전에 문서·plan을 함께 버전 수정한다. 각 세션이 독자적으로 분할을 바꾸지 않는다.

## 1. 질문과 비교 단위

일반 추천 정책으로 수집한 기록에서 학습 데이터를 정제·증강했을 때, 이후의 일반 노출 평가와 무작위 노출 평가에서 효과가 각각 유지되는가?

- 6개 조건: baseline, random_drop, random_add, repeat_add, uniform_prune, coserec(insert-only).
- 백본: BPR, LightGCN, SASRec. seed 1, 총 18회.
- 일반 노출과 무작위 노출의 성능 차이만으로 인과 효과를 확정하지 않는다. 사용자·시점·시나리오·양성률이 다를 수 있으므로 지원 수와 분포를 함께 보고한다.
- 주 분석은 동일 백본·동일 평가 소스에서 baseline 대비 상대 변화다. random_drop/uniform_prune, random_add/repeat_add를 통제군으로 사용한다.

## 2. 원본과 시간 분할

배포: https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz

배포 MD5: `0820331067a3784d9691136f772b35a7`. MD5 검증 후 각 원본 파일의 SHA-256을 별도로 기록한다. gzip/tar와 실제 CSV 헤더 검사를 통과한 파일만 사용한다.

| 역할 | 원본 파일 | 원본 date 필드 범위(양 끝 포함) | 정책 |
|---|---|---|---|
| 학습 | log_standard_4_08_to_4_21_pure.csv | 20220408–20220417 | 일반 노출 |
| 검증·모델 선택 | 같은 일반 로그 | 20220418–20220421 | 일반 노출 |
| 관측 정책 테스트 | log_standard_4_22_to_5_08_pure.csv | 20220422–20220508 | 일반 노출 |
| 무작위 노출 테스트 | log_random_4_22_to_5_08_pure.csv | 20220422–20220508 | 무작위 노출 |

- 원본 `date`의 달력 기준을 그대로 쓰고 `time_ms`와의 관계·타임존을 기록한다. time_ms 정렬과 날짜 경계가 일치하는지 검사한다. 시스템 로컬 타임존 변환으로 날짜를 바꾸지 않는다.
- event_id는 `(원본 파일명, 원본 행 번호)`로 고정한다. 정렬 키는 `(time_ms, event_id)`다. 행을 무작위 분할하지 않는다.
- `is_rand`, date, timestamp, user_id, video_id, is_click, tab의 유효성·누락과 원본 행 수를 점검한다. 실제 통계는 manifest에 기록한다.
- 무작위 로그 전체는 최종 테스트다. 조기 종료, 파라미터 선택, 편집 후보 선택에 사용하지 않는다. 테스트를 여러 번 보고 설정을 고르면 새로운 프로토콜 버전/평가 분리가 필요하다.
- 4/22 이후 일반 로그도 학습에 넣지 않는다. 검증 완료 후 train+valid 재학습도 이번 v1에는 하지 않는다.
- 추가 5-core나 사용자 무작위 샘플링은 적용하지 않는다. Pure 원본 전체에서 아래의 명시된 학습 가능 대상만 정한다.

## 3. 라벨·학습 입력·ID와 평가 대상 고정

주 라벨은 원본 `is_click`의 0/1이다. 단일 열에서 valid_play를 의미하는 등 UI에 따른 의미는 공식 정의를 따른다. 모든 행을 '관심 있음'으로 취급하거나 is_like/long_view와 섞지 않는다. tab별 양성률과 표본 수도 기록한다.

### 학습

- 협업 필터링 세 백본의 학습 입력은 학습 기간 일반 로그 중 `is_click=1` 이벤트다. rating=1, timestamp=time_ms로 변환한다. 0 반응은 원본 노출 기록에 보존하되 양성 연결로 넣지 않는다.
- 자연적으로 반복된 양성 시청 이벤트를 보존한다. 이벤트 수와 unique (user,item) 수를 모두 기록한다. repeat_add는 여기에 합성 복제 이벤트를 추가한다.
- vocabulary와 eligible 사용자는 **편집 전 학습 양성 이벤트만**으로 한 번 고정한다. SASRec의 다음 아이템 학습을 위해 baseline 양성 이력이 2개 이상인 사용자를 공통 eligible로 정한다. 이 제외 수를 보고한다. 아이템 vocabulary는 이 eligible 사용자들의 편집 전 학습 양성에 나온 아이템이다.
- 이후 모든 모델·편집 조건이 같은 vocabulary/eligible 집합을 사용한다. 학습 신호가 없는 무작위 전용 아이템을 임의 임베딩으로 평가하지 않는다. 전체 7,583개와 실제 학습 vocabulary의 차이를 명시한다.

### 검증과 테스트

- 검증/각 테스트의 평가 가능 이벤트는 고정 eligible 사용자와 학습 vocabulary의 아이템에 해당하는 원본 노출 이벤트(0/1 모두)다. cold user/item 제외는 **baseline 학습 집합 기준**이며 조건별로 다시 정하지 않는다.
- 원본 전체 건수, 학습 가능 제외 건수/비율, 남은 사용자·상품·이벤트·양성/음성·tab 분포를 소스별 보고한다. 결과의 대상은 이 warm 평가 집합이며 전체 서비스의 cold-start 성능으로 확장하지 않는다.
- 반복 노출을 보존하고 이미 학습에서 본 상품도 점수를 매긴다. 원래 반응 예측 과제이므로 기존 full-sort의 train-seen mask를 이 평가에 적용하지 않는다.
- 모든 조건에서 원본 event_id와 평가 집합 해시가 같아야 한다. pruning으로 이력이 없어진 사용자를 조건별로 빼지 않는다. 공통 fallback은 해당 조건의 이력이 0인 사용자에게 모든 아이템 점수 0, 순위 동점은 item_id 오름차순이다. 적용 사용자 수를 보고한다. padding 없는 빈 이력으로 학습을 시도하지 않는다.

## 4. 정제·증강

예산은 위에서 고정한 편집 전 학습 양성 이벤트 수 N의 `floor(0.05*N)`개다. baseline은 0개다. 동일 기법의 실제 편집 파일은 3개 백본이 그대로 공유한다.

- random_drop: 양성 이벤트를 균등 비복원 추출해 삭제.
- uniform_prune: 기존 균등 무작위 삭제 구현 유지. random_drop과 동일 분포의 별도 표본이라는 점을 표시한다.
- repeat_add: 기존 양성 이벤트를 복제. 복제 개수, 동일 pair/event의 증가량, timestamp 규칙을 기록한다. 기존 타임스탬프를 유지하고 deterministic한 합성 event_id를 붙인다.
- random_add: 고정 vocabulary에서 학습 양성에 없는 쌍을 균등 추출해 합성 양성으로 추가. 기존 알고리즘의 사용자 학습 기간 안 timestamp 규칙을 따른다.
- coserec: **insert-only, sub_frac=0**, cooccurrence cosine/top_n=20/history_length 가중치. 이웃과 가중치는 원본 학습만으로 계산한다. 치환·삭제를 섞지 않는다.
- augmentation 후보는 **학습 기간에 실제 노출돼 is_click=0으로 관측된 쌍도 제외**한다. 이 금지 집합은 train-only이며 random_add와 coserec에 공통 적용한다. 동일 쌍에 0/1 반응이 모두 있으면 기존 양성 쌍 제외 규칙도 적용된다. 후보가 부족하면 실제 예산 미충족을 실패로 보고하고 조용히 예산을 줄이지 않는다.
- 검증/테스트에서 관측됐다는 이유로 후보를 제거하거나 미래 반응으로 합성 라벨을 바꾸지 않는다. 데이터 준비가 테스트 파일을 가지고 있어도 편집 어댑터에는 train-only 입력만 전달한다.
- 기존 Amazon contract의 `heldout_pairs(valid/test)` 후보 제외를 그대로 호출하면 미래 평가 정보를 편집에 쓰게 된다. **Pure 전용 어댑터를 구현**하고 위 규칙을 적용한다. train-only로 생성된 합성 쌍이 나중에 테스트 쌍과 겹치는 것은 정답을 읽은 누출과 다르며, 편집을 고정한 후 중복 수만 감사한다. 원본 이벤트를 직접 복사하는 누출은 금지한다.
- 측정 예산은 이벤트 다중집합의 실제 추가/삭제 수다. event_id, row 수, unique pair 수, timestamp 범위, 입력/출력 SHA-256을 manifest에 기록한다.

## 5. 학습·모델 선택

- 모든 조건: seed 1, embedding/hidden 64, lr=0.001, train_batch_size=2048, eval_batch_size=4096, 최대 300 epochs, eval_step=5, stopping_step=4. 나머지는 저장소 백본별 config를 복사해 Pure config로 고정한다. 실제 resolved config 전체를 보관한다.
- 모델 선택: **일반 로그 검증 집합의 사용자 가중 AUC(GAUC)**. 아래 정의를 사용한다. 최고 점수보다 **엄격하게 클 때만** patience를 초기화하고 최적 체크포인트를 갱신한다. 동점은 앞선 체크포인트를 유지한다. 비개선 검증이 5회 연속이면 종료한다. 이는 기존 RecBole의 동점 개선 처리와 다른 pure-v1 규칙이다.
- GAUC 지원 사용자가 0이면 학습 전 실패한다. 최종 random/standard test는 선택이 끝난 동일 체크포인트를 평가한다.
- SASRec: max_history=50, 2층/2헤드, hidden 64, CE 학습. 평가 입력 이력은 해당 조건의 **편집된 train 종료 시점 이력**으로 고정한다. valid나 test의 양성/음성/정답을 이력에 추가하지 않는다. 미래 이벤트의 item_id가 입력에 섞이지 않는지 L이 검사한다.
- Pure가 이력을 잘라낸 부분 데이터임을 보고한다. repeat_add의 연속 복제 효과를 순차 추천 개선과 구분한다. Baby의 G 전용 시퀀스 수정이나 valid를 history에 추가하는 기존 평가를 무검토 재사용하지 않는다.
- CPU 프로세스당 4스레드, 한 머신 한 학습. 메모리·배치 변경이 필요하면 공통 config/lock 버전을 먼저 바꿔 전 조건에 적용한다. jemalloc 등 실행 환경 변경은 기록한다.

## 6. 평가 지표와 해석

### 주 지표: 관측된 노출 이벤트 반응 예측

standard_valid / standard_test / random_test 각각:

- pooled ROC-AUC: 모든 eligible 이벤트의 0/1과 raw model score로 계산. 한 클래스만 있으면 undefined 및 지원 수를 보고한다.
- GAUC: 각 사용자에게 0과 1이 모두 있는 경우만 사용자 AUC를 구하고, 해당 사용자의 평가 이벤트 수를 가중치로 평균한다. 제외 사용자·이벤트 수를 함께 보고한다.
- 사용자별 macro AUC도 함께 기록해 다활동 사용자의 영향과 구분한다.
- BPR/LightGCN/SASRec raw score는 확률로 보정된 값이 아니다. sigmoid만 취해서 보정된 CTR이라고 부르거나 그대로 logloss를 비교하지 않는다. 이번 v1의 주 지표에 logloss는 넣지 않는다.
- UI별 is_click 의미 차이가 있으므로 tab별 AUC·지원 수도 보조 결과로 기록한다. 무작위 테스트의 random pool/warm 대상이라는 평가 범위를 표시한다.

### 보조 지표: 노출 후보 안 순위와 추천 인기 집중도

- 노출 후보 순위: 평가 소스별·사용자별 실제 노출된 unique 아이템을 후보로 묶고, 반복 반응은 `any(is_click=1)`을 이진 관련도로 집계한다. 고정 train 이력의 모델 점수로 순위를 매겨 NDCG/Recall@10/20/50을 계산한다. K는 min(K, 후보 수), 양성이 없는 사용자는 제외하고 지원 수·후보 수 분포를 보고한다. 이 집계는 이벤트 AUC와 다른 단위이며, 작은 후보 집합의 높은 순위 성능을 전체 상품 검색 성능으로 부르지 않는다.
- 전체 vocabulary top-50: 원래 학습 집합에서 고정한 공통 사용자에게 seen mask 없이 생성한다. ARP/Gini/Coverage/APLT@10/20/50은 이 목록에 계산한다. 인기도는 편집 전 학습의 양성 **이벤트 빈도**로 고정하고 head는 상위 20%, 동점은 item_id 순이다. 실제 반복 시청과 합성 복제도 구분해 기록한다.
- full-vocabulary 정확도에서 관측되지 않은 모든 pair를 음성으로 채우지 않는다. 무작위 로그는 모든 사용자–상품 조합의 선호 정답이 아니다. ARP/Gini 개선만으로 진짜 선호 예측 개선이라고 결론 내리지 않는다.
- standard_test와 random_test의 동일 사용자 교집합에서도 AUC/support를 보조 보고하되, 이 경우에도 양성률·tab·아이템 분포가 달라 완전한 인과 비교라고 주장하지 않는다.

## 7. 구현 완료·학습 시작 조건

A가 아래를 생성하고 L이 검증할 때만 lock `ready=true`를 발행한다.

- source archive/file SHA-256, train/valid/standard_test/random_test event hashes, date와 row counts.
- 전체/eligible/excluded 사용자·아이템·이벤트·라벨 분포, 공통 vocabulary/ID mapping 해시.
- 원본 학습, 6종 편집 train, 금지 쌍(train-only) 해시 및 실제 예산. 같은 기법의 백본별 입력 일치.
- protocol/config SHA-256과 실행 코드 git commit. lock은 생성 실행 커밋을 참조하며 lock 자체 커밋과 구분한다.
- split 겹침·미래 이력·테스트를 수정해도 train/편집 결과가 바뀌지 않음·무반응 보존·known-negative 증강 제외·빈 이력 fallback 검사.
- AUC 동점/단일 클래스/가중치, 순위 동점/K보다 작은 후보·반복 노출 집계, popularity 분모의 손계산 사례.
- SASRec valid/test 입력이 같은 train cutoff를 쓰고 라벨에 따라 변하지 않음. 모델 adapter가 공통 사용자·아이템 집합을 유지함.
- baseline 1~2 epoch smoke, 체크포인트 저장·복원·노출 점수 export·실제 평가 성공. 메모리 최고값과 시간 측정. smoke 결과는 최종 CSV에서 제외.
- 전체 dry-run 18개 유일 조합, A–F 2개 / G–L 1개. 부적합 lock, 다른 코드/입력 해시, 이미 실행 중인 동일 큐는 기동 거부.

실행 코드를 바꾸거나 평가 오류를 고치면 lock 버전을 갱신하고 영향을 받는 결과의 재실행 필요 여부를 기록한다. 세션별 편의 수정 결과를 한 표에 섞지 않는다.

## 8. 결과와 보존

런타임: `runs/kuairand_pure/pure-v1/`. Git 결과: `experiments/kuairand_pure/results/session_<문자>/`.

각 run은 최적 체크포인트 복원, random/standard 이벤트 점수 생성, 두 소스 평가, 지표 파일 저장까지 끝나야 completed다. 지표에는 protocol, lock/code/data/config/edited-train hash, method/model/seed, 실제 예산, best_epoch, valid score, 평가 소스, 지원 수와 예외 수를 포함한다. `running`, `training_done`, `scored`, `completed`, `failed`를 구분한다.

B가 18개 run을 모아 lock 일치, 누락·중복, 기법별 편집 해시, 평가 분모, 최대값/범위와 최적 epoch를 감사한다. seed 1 결과만으로 통계적 유의성을 주장하지 않는다. 데이터·가중치·점수 원본은 별도 보관하고 Git에는 지표·manifest·해시·텍스트 로그를 올린다. 기존 Baby Release 자산을 덮어쓰지 않으며 Pure prefix와 새 버전으로 구분한다.

## 공식 근거

- https://kuairand.com/ : 버전·원본 로그·라벨·date/time_ms/is_rand/tab 정의와 Pure의 불완전한 시퀀스 한계.
- https://zenodo.org/records/10439422 : 공식 파일 및 MD5.
- 위의 split 날짜, train-only 편집, GAUC 모델 선택과 세션 배분은 이번 연구가 정의한 pure-v1 규칙이다.

## 구현 명확화 r1 · 원본 날짜와 학습 모집단 (A, 2026-11-15)

분할 날짜·라벨·예산 비율·학습 설정은 변경하지 않는다. 실제 입력으로 다음을 확인했다.

- 일반 초기 로그 실제 date 최소는 20220409다. 허용 범위 안이므로 4/08 행을 만들지 않는다.
- `time_ms`를 Asia/Shanghai로 변환한 날짜와 원본 date가 다른 행은 초기 일반 9,210건, 후기 일반 2,716건, 무작위 8,627건이다. train/valid 전역 timestamp 구간은 2,875,776ms, valid/standard_test는 3,561,685ms 겹친다. **원본 date를 분할 기준으로 유지**하고 timestamp는 각 train 이력 내부의 정렬에 쓴다. 원본 시간이나 날짜를 보정·삭제하지 않는다. 동일 사용자 train/valid timestamp 역전은 준비 manifest에 따로 기록한다(현재 0명). 따라서 전역 timestamp 구간이 엄격히 분리됐다고 표현하지 않는다.
- 학습 기간 일반 양성 전체 490,326건에서 baseline 이력 2개 미만 사용자를 제외한 **공통 eligible 학습 양성 N=488,927건**이 실제 편집·학습 입력이다. 예산은 floor(0.05*N)=24,446이다. 이 모집단으로 사용자 23,655명과 아이템 7,083개를 고정한다. 제외된 1,399개의 단일 양성은 모델/편집 입력에 넣지 않는다.
- RecBole 1.2.1의 세 모델 구현을 사용하되, 고정 ID dataset adapter와 Pure 학습/평가 루프를 별도로 둔다. LightGCN의 제거된 SciPy DOK `_update` 호출은 같은 binary 정규화 인접행렬을 만드는 CSR 연산으로 대체한다. 자연 반복·합성 복제는 학습 이벤트의 반복 가중치에 남고 그래프 연결 자체는 기존 RecBole처럼 binary다. BPR의 설정 `reg_weight`는 기존 RecBole BPR 구현에서도 사용하지 않는 값이며 새로운 L2 항을 임의로 추가하지 않는다.
- SASRec은 각 편집 train의 모든 prefix/다음 아이템 학습 예제를 만든다. 평가의 마지막 50개 이력은 train만으로 고정하며, padding 토큰 0은 추천 vocabulary에서 제외한다. 빈 이력 사용자에게는 모델과 무관하게 모든 후보 점수 0을 적용한다.

이 명확화와 구현은 L의 독립 검증 대상이며, 검증 전 lock은 ready=false다. 오류로 위 수치나 실행 코드가 바뀌면 새 코드/데이터 서명에 대한 검증을 다시 받아야 한다.

## 구현 명확화 r2 · L의 독립 검증 (L, 2026-11-15)

r1의 규칙·수치·실행 결과는 바꾸지 않는다. 독립 검증 중 문서에 빠져 있던 두 가지만 명시한다. 어느 쪽도 학습 입력, 편집 결과, 지표 값을 바꾸지 않는다.

- **인기도 head 크기:** "상위 20%"는 `round(0.2 × 어휘 수)`개로 정한다. 어휘 7,083개면 1,417개(0.2×7,083=1,416.6)다. 정렬은 편집 전 학습 양성 이벤트 빈도 내림차순, 동점은 item_id 오름차순이다. 경계 빈도 74에 17개 아이템이 동점으로 걸쳐 있어 floor(1,416개)와는 head 구성이 한 개 다르다. A의 구현(`prepare.py`)은 이미 이 규칙이며, L이 원본에서 계산한 빈도표로 확인했다.
- **환경 기록의 cgroup 파일:** 큐는 CPU·메모리 한도를 `environment.json`에 기록하되, 호스트가 cgroup v2(`cpu.max`, `memory.max`)가 아닌 v1 구조라서 파일이 없으면 `unavailable`로 기록하고 계속한다. 이 기록은 결과에 영향이 없다. 수정 전에는 v1 호스트에서 `ready=true` 이후 첫 run 직전에 `FileNotFoundError`로 큐가 죽었다(세션 I가 발견, L이 같은 호스트에서 재현·확인).
