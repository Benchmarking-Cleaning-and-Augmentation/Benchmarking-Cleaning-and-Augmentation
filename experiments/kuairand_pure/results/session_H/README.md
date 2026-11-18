# KuaiRand-Pure · Session H · repeat_add × SASRec (pure-v1)

**상태: 학습 전 대기(`waiting_for_protocol_lock`). 학습·점수 생성·평가는 하나도 실행하지 않았습니다.**

- `youngmin` `3c15350` 기준으로 A의 공통 실행기와 draft `protocol-lock.json`이 올라와 있지만 `ready=false`입니다. `reviews/session_L.json`(L의 독립 검증)이 아직 없습니다.
- 그래서 환경 확인, 원본 다운로드, 담당 기법 검토, A의 준비 스크립트로 해시 재현만 했습니다. 개인별 분할, 평가기, 학습 입력은 만들지 않았습니다.
- torch 버전 불일치는 **해결했습니다.** 환경에서 `download.pytorch.org`가 허용되어 `torch 2.15.0+cpu`를 별도 가상환경 `.venv-pure`에 설치했고, 이제 lock의 코드·입력·패키지가 모두 일치합니다. 남은 장애물은 L의 독립 검증과 `ready=true` 발행입니다.

## 실행 환경

[prelock-environment.json](prelock-environment.json)에 정리했습니다.

- CPU 4코어(Intel Xeon @ 2.10GHz), RAM 15GiB, GPU 없음, 여유 디스크 약 20GB
- 다른 학습 프로세스는 실행 중이 아니었습니다.
- 이 머신에는 Baby Products 세션 H의 완료 산출물(`runs/baby_products`)이 남아 있으며 손대지 않았습니다. Pure 산출물은 `runs/kuairand_pure/pure-v1`에 따로 씁니다.
- Python 3.12.3, PyTorch 2.15.0(CPU), RecBole 1.2.1, pandas 3.1.1을 씁니다. jemalloc을 쓸 수 있습니다.

## 원본 다운로드 확인

[raw-data-check.json](raw-data-check.json)에 정리했습니다.

- `KuaiRand-Pure.tar.gz`는 47,432,272 bytes이고, MD5 `0820331067a3784d9691136f772b35a7`가 PROTOCOL과 일치합니다. gzip과 tar 검사도 통과했습니다.
- CSV 6개의 SHA-256과 헤더를 기록했습니다. 로그 3개의 헤더는 모두 같습니다.
- 행 수는 standard 1,141,112 + 295,497 = 1,436,609건, random 1,186,059건으로 공식 수치와 일치합니다.
- 원본은 `data/raw/kuairand_pure/`에만 있고 Git에는 넣지 않았습니다.

## A·L에게 전달할 사항 (데이터 점검)

[review/date-boundary-check.json](review/date-boundary-check.json)에 정리했습니다. 프로토콜을 바꾸자는 것이 아니라, lock을 만들 때 확인하고 기록해 달라는 요청입니다.

1. **학습 기간의 실제 첫 날짜:** `log_standard_4_08_to_4_21_pure.csv`의 `date` 최솟값은 20220409입니다. 학습 범위 20220408–20220417 안에 실제로는 4/08 데이터가 없습니다.
2. **date와 time_ms의 불일치:** UTC+8로 바꾼 time_ms의 날짜와 `date`가 99.08~99.27%만 일치합니다. 불일치 행은 모두 `hourmin`이 0(일부 100)이고 전날 21:49~23:59 사이입니다. `date`/`hourmin`이 반올림한 시각을 기준으로 붙은 것으로 보입니다. 그래서 `date`는 time_ms 순서와 단조롭지 않습니다(PROTOCOL 2절 검사 항목).
3. **분할 경계의 영향:**
   - date로 나누면 train과 valid가 4/17 자정 근처에서 time_ms상 겹칩니다(train 1,335건이 가장 이른 valid 이벤트보다 늦고, valid 40건이 가장 늦은 train 이벤트보다 이릅니다).
   - 그래도 **사용자별로는 겹침이 0명**입니다. 모든 사용자에서 valid 이벤트가 자기 마지막 train 이벤트보다 뒤에 있습니다. 따라서 date 기준 분할이 SASRec 입력 이력에 미래 이벤트를 넣지는 않습니다.
   - valid와 standard test 경계에서도 1,204건이 time_ms상 겹칩니다.

## 담당 기법 검토 · repeat_add × SASRec

[review/repeat_add_review.py](review/repeat_add_review.py)와 [review/repeat_add_review.json](review/repeat_add_review.json)에 정리했습니다.

- 읽기 전용 분석이며 lock 이전의 **잠정값**입니다. 공식 값은 A의 lock과 manifest를 따릅니다.
- 학습 기간 일반 로그만 읽었습니다. 테스트 로그는 아래 마지막 항목의 (user, item) 겹침 수에만 썼고, 테스트 라벨은 쓰지 않았습니다.

**잠정 학습 집합 (PROTOCOL 3절 정의)**

| 항목 | 값 |
|---|---:|
| 학습 기간 노출 / 클릭률 | 1,055,237 / 0.465 |
| is_click=1 이벤트 (전체 사용자) | 490,326 |
| eligible 사용자 (양성 2개 이상) / 제외 | 23,655 / 1,399 |
| N (eligible 양성 이벤트) | 488,927 |
| 예산 floor(0.05·N) | 24,446 |
| 학습 vocabulary | 7,083 (전체 후보 풀 7,583) |
| unique (user, item) / 자연 중복 이벤트 | 483,563 / 5,364 |
| 자연 연속 반복(같은 아이템이 바로 이어짐) | 4,684 |
| 같은 사용자의 time_ms 동점 | 25,908 |

**repeat_add 편집의 효과 (A의 실제 편집 파일, seed 1)**

A의 `apply_methods.py`가 만든 `repeat_add/train_edited.csv`(SHA-256 `ff311551…`)를 `(사용자, timestamp, event_id)` 순서로 정렬해 측정했습니다. 합성 event_id는 `synthetic:repeat_add:s1:…`이라 같은 timestamp의 원본 뒤에 정렬됩니다. 측정 파일은 [review/repeat_add_actual_edit.json](review/repeat_add_actual_edit.json)입니다. 편집 전에 만든 시뮬레이션([review/repeat_add_review.json](review/repeat_add_review.json))과 몇 십 건 이내로 같습니다.

| 항목 | baseline | repeat_add |
|---|---:|---:|
| SASRec 학습 target 수 | 465,272 | 489,718 |
| "x 다음 x" target (연속 반복) | 4,684 (1.0%) | 27,937 (5.7%) |
| 합성 복제 중 바로 앞이 같은 아이템인 것 | – | 23,254 / 24,446 (95.1%) |
| 이력이 x, x로 끝나는 사용자 | 217 | 1,383 |
| 복제가 닿은 사용자 | – | 12,463 |
| 마지막 50개 이력 안에 든 합성 행 | – | 22,399 |
| 합성 행 때문에 마지막 50개에서 밀려난 원본 행 | – | 4,801 |

- 합성 24,446건은 모두 같은 timestamp의 원본 이벤트가 있습니다. 시뮬레이션에서 서로 다른 23,863개 이벤트가 복제됐고 그중 572개는 두 번 이상, 최대 3번 복제됐습니다.
- standard test 이벤트 중 해당 아이템이 사용자의 train 양성에 있는 비율은 0.053%, random test에서는 0.0007%입니다. 이 값은 eligible 사용자 기준이며 라벨과 무관합니다.

## 해석상 한계 · 연속 복제가 만드는 쉬운 다음 아이템 예측

1. **쉬운 target이 늘어납니다.** 같은 timestamp로 복제한 이벤트는 정렬 후 원본 바로 뒤에 붙습니다. 그래서 합성 복제의 약 95%(23,254/24,446)가 "직전 아이템을 그대로 맞히는" target이 됩니다. SASRec 학습 target의 약 4.7%가 이런 합성 연속 반복이 되고, 전체 연속 반복 비율은 1.0%에서 5.7%로 늘어납니다. 같은 이벤트를 BPR·LightGCN에서 가중치만 키우는 효과와 달리, SASRec에서는 **"마지막 아이템을 다시 예측하라"는 신호를 인위적으로 늘립니다.** 따라서 학습 손실이나 학습 중 next-item 정확도의 개선을 순차 추천 능력의 개선으로 해석하지 않습니다.
2. **평가에는 반복 노출이 거의 없습니다.** 평가는 노출 이벤트의 반응(AUC/GAUC)입니다. 그런데 테스트 노출 중 사용자가 이미 학습에서 클릭한 아이템은 standard 0.05%, random 0.0007%뿐입니다. 연속 복제로 배운 "직전 아이템 반복" 경향이 테스트 정답을 직접 맞히는 경로는 사실상 없습니다. repeat_add의 성능 차이가 생기면 반복 예측 능력이 아니라 **(a) 기존 양성의 가중치 증가, (b) 자기 전이(self-transition) 편향이 다른 아이템 점수를 바꾸는 효과, (c) 아래 3번의 이력 창 축소**의 합으로 해석해야 합니다. 이 실험만으로는 셋을 분리할 수 없습니다.
3. **이력 창이 줄어듭니다.** SASRec은 train 종료 시점의 마지막 50개 이력만 입력합니다. 합성 행 22,399개가 그 창 안에 들어가 원본 4,801개를 밀어냅니다. 이력이 x, x로 끝나는 사용자도 217명에서 1,383명으로 늘어, 평가 입력 자체가 baseline과 달라집니다. Pure는 원래 후보 풀 밖 행동이 지워진 불완전한 이력이라 이 축소의 영향이 더 클 수 있습니다.
4. **실제 반복 시청과 구분합니다.** 자연 반복(중복 이벤트 5,364, 연속 반복 4,684)은 실제 재시청입니다. 합성 복제와 섞어 "반복 소비 모델링 개선"이라고 해석하지 않습니다. D(BPR·LightGCN)와 같은 편집 파일을 쓰더라도, 순서를 쓰는 SASRec에서만 1번과 3번 효과가 생긴다는 점을 결과에 함께 적습니다.
5. **배치 규칙이 결과를 바꿉니다.** A의 규칙은 원본 timestamp를 유지하고 합성 event_id(`synthetic:…`)를 붙이는 것입니다. 이 id는 같은 timestamp의 모든 원본 뒤에 정렬됩니다. 같은 사용자에게 time_ms 동점이 25,908건 있어서, 합성 복제가 항상 자기 원본 **바로 뒤**에 오는 것은 아니고(95.1%만 바로 앞이 같은 아이템) 동점 원본들 뒤에 올 수도 있습니다. 이 세션은 규칙을 바꾸지 않고 lock의 규칙을 그대로 따릅니다. 실제 증가량(연속 반복 +23,253)은 lock의 manifest에 없으므로, 이 문서의 수치를 결과 해석에 함께 적습니다.

## lock 재현 결과 (이 머신, A의 코드로 준비·편집만 실행)

`prepare.py`와 `apply_methods.py`를 A가 정한 그대로 실행하고, `protocol_lock.identity()`를 draft lock과 비교했습니다. 학습은 하지 않았습니다. 산출물은 `runs/kuairand_pure/pure-v1/`에만 있고 Baby Products 산출물은 건드리지 않았습니다.

| 항목 | 결과 |
|---|---|
| 코드·config·PROTOCOL 해시 15개 | 일치 |
| 원본 CSV 3개, train/valid/test, ID mapping, train-only 파일 | 일치 |
| 편집 6종 train SHA-256 (repeat_add `ff311551…` 포함) | 일치 |
| `inputs_signature` (`b7b1778d…`) | 일치 |
| 패키지 버전 (`.venv-pure`: torch 2.15.0+cpu, recbole 1.2.1, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1) | 일치 |
| `protocol_lock.py verify` | `ready=false` 때문에 거부(정상) |
| A의 Pure 검사 (`pytest experiments/kuairand_pure/checks`) | 19개 통과 |
| `run_experiments.py --shard H --dry-run` | `repeat_add SASRec seed=1` 1개 |

- 같은 입력에서 해시가 그대로 재현되므로, 이 머신의 데이터 준비는 A의 것과 같습니다.
- **torch 불일치와 해결:** 처음에는 `download.pytorch.org`가 이 환경의 프록시에서 403이라 `+cpu` 휠을 받지 못하고 PyPI의 `torch 2.15.0`(`__version__` 2.15.0+cu132, CPU로 실행)만 있었습니다. `verify`는 버전 문자열을 정확히 비교하므로 이대로면 `ready=true`가 되어도 큐가 거부됩니다. 환경의 허용 호스트에 `download.pytorch.org`가 추가된 뒤 `.venv-pure`(Python 3.12)에 `torch==2.15.0+cpu`를 설치해 해결했습니다. 기존 `.venv`(Baby Products용)는 그대로입니다. lock과 코드는 바꾸지 않았습니다.
- `.venv-pure`는 RecBole을 `--no-deps`로 설치하고 `requirements-runtime.txt`로 나머지를 채웠습니다(RecBole 1.2.1의 `ray` 핀 때문에 필요한 Baby Products와 같은 방식). `pip`가 RecBole의 `colorlog`/`colorama` 핀 불일치를 경고하지만 A의 19개 검사와 dry-run은 통과합니다.

## lock 발행 후 할 일

1. 아래를 확인합니다.
   - lock의 `ready=true`
   - 실행 코드 커밋
   - protocol/config SHA-256
   - 원본·분할·ID mapping 해시
   - repeat_add 편집 train 해시. D와 같아야 합니다.
2. 같은 해시를 이 머신에서 재현합니다.
3. dry-run에서 H가 정확히 1개(repeat_add SASRec)로 나오는지 확인합니다.
4. 한 머신에서 큐 하나로 학습합니다.
   - seed 1, 예산 5%, 최대 300 epochs, 5 epochs마다 검증
   - valid GAUC가 엄격히 개선될 때만 최적으로 갱신하고, 비개선 5회 연속이면 종료합니다.
5. 최적 체크포인트로 standard/random test 점수를 만들고 평가합니다. 학습, 점수 생성, 평가가 모두 성공해야 `completed`로 보고합니다.
6. 위 해석상 한계와 함께 실제 연속 반복 증가량을 결과 README에 다시 기록합니다.
