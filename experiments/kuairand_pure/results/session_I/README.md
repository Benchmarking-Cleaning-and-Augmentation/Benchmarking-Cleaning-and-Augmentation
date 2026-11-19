# Pure 세션 I · random_add × SASRec 결과와 사전 점검

상태: **completed** (seed 1, locked run). 학습·최적 체크포인트 복원·점수 생성·평가가 모두 성공했고 종료 코드는 0이다. `random_add-SASRec-s1`, lock `4e48c34271ac…`, 코드 커밋 `86fe0d8ff6`. 기존 Baby Products 작업·결과는 변경하지 않았다. 아래 "사전 준비와 점검" 절은 학습 전에 남긴 기록이다.

## 결과 (seed 1, pure-v1)

- 최적 epoch **25**(valid GAUC **0.59088**). 5회 연속 비개선(epoch 30–50)으로 epoch 50에서 조기 종료, 학습한 epoch 50개.
- 편집 train sha256 `7c05caf8f39f37a3…`(lock과 일치), 합성 24,446건, 빈 이력 사용자 0명.
- 소요 시간 7.7시간(마지막 시도만, 이전 시도 시간은 포함하지 않음), 최대 메모리 3.4GiB. jemalloc 사용([environment.json](environment.json)의 `allocator_env`).
- 공통 감사 함수(`audit_results.audit`)를 제 폴더만 담은 임시 루트로 실행하면 완료 1건, 이 run에 대한 오류 없음.

| 평가 소스 | 이벤트 | 양성 | 사용자 | pooled AUC | GAUC | macro AUC |
|---|---:|---:|---:|---:|---:|---:|
| standard_valid | 81,957 | 37,153 | 17,859 | 0.61717 | 0.59088 | 0.58951 |
| standard_test | 270,957 | 121,504 | 22,878 | 0.60597 | 0.58068 | 0.58224 |
| random_test | 1,001,763 | 179,952 | 23,655 | 0.58179 | 0.61742 | 0.61828 |

GAUC(사용자 가중 AUC)가 모델 선택 지표이며 valid 값이 위 최적 점수와 같다. 전체 지표와 보조 지표는 [random_add-SASRec-s1.metrics.csv](random_add-SASRec-s1.metrics.csv)(57행)와 [metrics.json](random_add-SASRec-s1.metrics.json)에 있다. 이 지표는 노출 반응 예측이며 standard_test와 random_test는 양성률·사용자·시점·시나리오가 달라 한 숫자로 섞거나 인과 효과로 해석하지 않는다. seed 1 단일 실행이라 통계적 유의성을 주장하지 않는다.

### 재시작 기록

처음 시도는 머신 재부팅으로 두 번 끝까지 가지 못했다(epoch 11, epoch 28에서 중단). 모두 epoch 1부터 다시 시작했고 같은 lock·코드·설정이다. 겹치는 검증 지점의 점수가 소수점 아래까지 같았다(첫 시도 epoch 5·10, 둘째 시도 epoch 5–25와 마지막 시도 비교). 같은 seed에서 결과가 재현됨을 보여주지만, 첫 두 시도는 끝까지 가지 못해 전체 경로를 비교한 것은 아니다. 로그에 재시작 표시(`=== restart … ===`)가 있다. 완료된 run은 마지막 시도(2026-11-18 05:26–13:07 UTC)다.

### 가중치 보관

**`not_uploaded`.** 가중치와 점수·top-50 내보내기는 이 컨테이너의 런타임에만 있고 외부로 올리지 않았다. 컨테이너가 재부팅·회수되면 사라진다. 크기와 SHA-256은 [weights.json](weights.json)에 있다(체크포인트 2.2MB, 아카이브 2.1MB). 로컬 경로는 공유 링크가 아니다.

## 사전 준비와 점검 (학습 전 기록)

- 독립 머신: CPU 4코어(Intel Xeon 2.30GHz), 메모리 15.7GiB, 디스크 여유 약 18GiB, GPU 없음. 점검 당시 학습 프로세스 없음. 자세한 값은 [preflight-environment.json](preflight-environment.json), 패키지 목록은 [preflight-environment.txt](preflight-environment.txt).
- 공식 archive MD5(`0820331067a3784d9691136f772b35a7`)와 SHA-256(`c814bf6f…20cbf0`)이 lock과 일치. 원본은 `data/raw/kuairand_pure/`에 있고 Git에는 올리지 않았다.
- A의 `prepare.py`(21초)와 `apply_methods.py`(24초)를 실행해 draft lock과 비교했다. **원본·분할·ID mapping·6종 편집 train 등 26개 입력 해시가 모두 일치**(불일치 0). 실행 코드는 lock의 코드 커밋(`667d3ea`) 이후 바뀌지 않았다.
- Pure 전용 `.venv-pure`를 새로 만들었다(`torch 2.15.0+cpu`, recbole 1.2.1, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1). lock의 packages와 일치하고 Pure 자체 점검 19개가 통과한다. 기존 Baby용 `.venv`는 그대로다.
- `verify(require_ready=False)`는 통과, `verify()`는 `ready=false`를 의도대로 거부한다. `--shard I --dry-run`은 **random_add SASRec seed=1 정확히 1개**이고 `training_started=false`.

## 막고 있는 것

1. L의 `reviews/session_L.json`과 `ready=true` lock. 현재 둘 다 없다.
2. **cgroup v1 머신에서의 큐 중단** ([proposals.md](proposals.md) 1번). `run_experiments.py`가 `/sys/fs/cgroup/cpu.max`와 `memory.max`를 무조건 읽는데 이 머신에는 없다. lock이 ready가 되면 학습 전에 `FileNotFoundError`가 난다. 공통 코드는 lock에 묶여 있어 고치지 않고 A에게 제안만 남겼다.

## random_add 편집과 SASRec 입력 점검 (담당 책임)

스크립트 [review/random_add_review.py](review/random_add_review.py)는 A의 `apply_methods.edit`와 `models.histories/SequenceExamples`를 **수정 없이 불러서** 실제 준비 데이터에 적용한다. 결과는 [review/random_add_review.json](review/random_add_review.json). 모두 통과했다(`verdict.all_passed=true`).

| 검사 | 결과 |
|---|---|
| 합성 행 수 = floor(0.05·N), N=488,927 | 24,446 = 24,446, 삭제 0, 원본 행 불변 |
| 편집 train 해시 = lock | `7c05caf8…bebc5ed` 일치 |
| 합성 쌍이 train 양성 쌍 / **train의 is_click=0 쌍**과 겹침 | 0 / **0** |
| 합성 쌍 중복, 사용자·아이템이 고정 eligible/vocabulary 밖 | 0, 0 / 0 |
| 합성 timestamp가 사용자 train 양성 [최소, 최대] 밖 | 0 |
| 합성 timestamp가 해당 사용자의 첫 valid 이벤트 이후 | 0 |
| 합성 날짜가 20220417 이후 | 0 |
| 편집 재계산 해시가 파일과 같음, `apply_methods.py`가 valid/test 파일 이름을 언급 | 일치, 언급 없음 |
| `label`·`tab`·`is_rand`·`date`를 무작위로 섞어도 SASRec 이력/학습 예제가 같음 | **동일** |

**timestamp 누출 점검.** 합성 timestamp는 쌍을 먼저 받아들인 뒤, 해당 사용자의 학습 양성 [최소, 최대] 안에서 균등하게 뽑는다. 아이템·라벨과 독립이고 valid/test 정보가 들어갈 길이 없다. 합성 timestamp 최댓값(1650209488006)은 전체 valid 최솟값(1650207850713)보다 크지만, 이는 원본 date와 time_ms가 어긋난 행 때문에 생기는 **전역** 경계 겹침(PROTOCOL r1에 기록된 2,875,776ms)이고 같은 사용자 안에서는 겹치는 이벤트가 0이다.

**label 입력 점검.** SASRec 이력·학습 예제 빌더는 `user_id`, `timestamp`, `event_id`, `item_id`만 읽는다. 합성 행은 `label=1`, `tab=-1`, `is_rand=0`이며 이 값은 모델 입력에 들어가지 않는다. valid/test 이벤트는 평가 이력에 추가되지 않는다.

**미래 쌍과의 우연한 중복(감사용, 후보 선택에는 쓰지 않음).** 합성 쌍 중 valid 11, standard_test 39, random_test 138쌍이 같은 (user,item)이다. 무작위 추출의 기대값(11.7, 38.6, 147.0)과 같은 수준이라 평가 정보를 읽고 고른 흔적이 없다. 세션 C의 같은 수치(11/39/138)와도 일치한다.

### SASRec 해석 때 반드시 같이 적을 것

- 합성 아이템이 사용자 이력의 **임의 시점**에 끼어든다. 사용자 15,135명(64.0%)의 마지막 50개 평가 이력에 합성 아이템이 하나 이상 있고, 18명은 마지막 학습 이벤트가 합성이다. 합성은 정답과 무관한 잡음이므로 학습 예제와 평가 입력 양쪽에서 SASRec의 다음 아이템 신호를 약하게 만들 수 있다. 이것은 누출이 아니라 설계의 결과이며, 결과 해석에서 별도로 밝혀야 한다.
- 합성 timestamp가 같은 사용자의 실제 이벤트와 같은 ms인 경우가 61건 있다. 정렬은 `(timestamp, event_id)`로 고정되어 결정적이다.
- random_add는 사용자와 아이템을 균등 추출하므로 꼬리 아이템 쪽으로 치우친다(세션 C의 [synthetic_profile](../../preflight/session_C/synthetic_profile.json) 참고). ARP/Gini/Coverage 변화는 선호 예측 개선과 구분해 보고한다.

## 학습 전에 확인할 것

1. L의 `reviews/session_L.json`과 `ready=true` lock. 새 코드 커밋으로 lock이 갱신되면 위 해시 비교와 `verify`를 다시 한다.
2. cgroup 문제(위 2번)가 해결된 코드 커밋.
3. `--shard I --dry-run`이 1개이고 같은 머신에 다른 큐가 없는지. 시작 시 minflt/sys로 할당기 필요 여부를 재고 `allocator_env`에 기록한다([proposals.md](proposals.md) 2번).
4. 완료 보고는 학습·점수 생성·평가가 모두 성공하고 `completed`일 때만 한다. 가중치는 업로드 확인 전까지 `not_uploaded`다.

## 추가 seed (pure-v1 lock 밖의 확장)

사용자 요청으로 seed 1 이후 같은 shard를 seed 2, 3으로 더 실행한다. **이 결과는 18개 locked run이 아니며 seed 1 결과와 한 표에 섞지 않는다.**

- **Pure:** [extension_I/run_seed.py](../../extension_I/run_seed.py)는 같은 ready lock을 검증한 뒤 `train.execute()`를 그대로 호출하고 **학습 seed만** 바꾼다. 편집은 locked seed-1 random_add 편집 그대로다(합성 이벤트 동일, 해시 `7c05caf8…`). 세션 C·H와 같은 규칙이다. 결과는 `results/extension_I_seed<N>/`에 쓴다.
- **Baby Products:** 공유 실행기의 `--seed`를 쓴다. 이 `--seed`는 편집 추출과 학습을 함께 바꾸므로 Pure와 규칙이 다르다(세션 C의 Baby 확장과 같다). 두 규칙의 결과를 한 표에 합치지 않는다.
- 순서: 이 세션의 locked seed 1 → Pure seed 2, 3 → Baby seed 2, 3. 한 머신에서 한 번에 하나만 돌리며 [extension_I/run_chain.sh](../../extension_I/run_chain.sh)가 앞 단계가 `COMPLETED`일 때만 다음으로 간다.
- 속도: 이 머신(CPU 4코어)에서 SASRec 한 epoch이 약 11분(첫 epoch 674초)이라 run 하나가 수 시간에서 하루 가까이 걸릴 수 있다. 조기 종료(최고 점수 갱신 없이 검증 5회)까지의 epoch 수는 실행 전에는 알 수 없다.
- seed 1 run은 jemalloc을 쓴다(`LD_PRELOAD`, `MALLOC_CONF`가 `environment.json`의 `allocator_env`에 기록됨). 처음 2분 안에 한 번 재시작했고(epoch 완료 전), page fault가 10초당 약 286만 회에서 약 850회로, sys 시간이 6초에서 0초로 줄었다. 학습 설정과 코드는 같다.
