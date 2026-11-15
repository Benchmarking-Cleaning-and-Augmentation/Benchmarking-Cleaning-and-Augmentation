# Pure 세션 J · 실행 전 준비

상태: **공통 Pure 실행기와 L 검증을 거친 ready lock 대기**. coserec(insert-only) × SASRec 한 run은 아직 시작하지 않았다. 기존 Baby Products 작업·결과(`runs/baby_products/`)는 변경하지 않았다.

- CPU 4코어(Intel Xeon 2.30GHz), 메모리 15GiB, 점검 당시 디스크 여유 약 20GiB, GPU 없음. 실행 중인 학습 프로세스 없음.
- 기존 `.venv`의 Python 3.12 / PyTorch 2.15.0(PyPI, CUDA 미사용) / RecBole 1.2.1 재사용 가능. jemalloc 설치됨. 버전은 [environment.txt](environment.txt).
- 공식 archive 다운로드, MD5(`0820331067a3784d9691136f772b35a7`) 일치, 압축 해제, 원본 3개 로그의 헤더·행 수·SHA-256을 확인했다. archive와 세 로그의 SHA-256은 세션 B 기록과 같다. 원본은 `data/raw/kuairand_pure_download/`에 두고 Git에는 올리지 않았다.
- 상세 수치는 [preflight.json](preflight.json).

## A·L에 전달할 점검 사항

1. **첫 일반 로그의 실제 날짜 범위는 20220409–20220421이다.** 20220408 행은 0건이다. 학습 범위 20220408–20220417은 양 끝 포함 조건이라 결과는 같지만, manifest에는 실제 최소 날짜를 적는 편이 정확하다.
2. **`date`/`hourmin`은 `time_ms`를 Asia/Shanghai로 바꾼 값을 시 단위로 반올림한 것으로 보인다.** `hourmin`은 24개 값(0, 100, …, 2300)뿐이다. date 일치율은 세 로그에서 99.08–99.27%이고, 불일치는 자정 직전 이벤트가 다음 날로 올라간 경우다. 그래서 date 순서와 `time_ms` 순서가 전역적으로 일치하지 않는다.
   - train/valid 경계: 자기 첫 valid 이벤트보다 늦은 train 이벤트를 가진 사용자는 0명(두 기간에 모두 있는 18,896명 중)이다. 사용자 단위의 미래 누출은 없다. 전역으로는 train 최대 시각보다 이른 valid 행이 40건이다.
   - valid/test 경계: valid 최대 시각보다 이른 standard_test 행이 47건, random_test는 0건이다.
   - 프로토콜대로 원본 `date`로 나누되, 정렬 키 `(time_ms, event_id)`와 함께 이 경계 수치를 lock manifest에 기록하기를 제안한다.
3. **예산 N의 정의를 lock에 명시해 달라.** 학습 기간 양성 전체는 490,326건(예산 24,516)이고, eligible 사용자(양성 2개 이상, 23,655명)의 양성은 488,927건(예산 24,446)이다. 제외되는 1,399명의 양성 이벤트를 편집 train에 남기는지도 같이 정해야 F와 J의 편집 train 해시가 같아진다.
4. **CoSeRec Pure 어댑터 요구사항.** 고정 소스 `method/coserec@9cf11dda`의 `coserec.apply()`는 그대로 재사용할 수 있지만 `main()`은 쓰면 안 된다. `main()`은 `contract.heldout_pairs(valid/test)`를 금지 쌍으로 넘겨 미래 평가 정보를 편집에 쓴다.
   - `apply(train, None, budget, default_rng(1), heldout=train_known_negative_pairs, top_n=20, sub_frac=0.0, stamp_mode="adjacent")`처럼 **train의 is_click=0 쌍**을 `heldout`으로 넘긴다. 기존 양성 쌍은 함수 안에서 자동 제외된다.
   - `apply()`는 후보가 부족하면 **예산을 덜 채운 채 조용히 반환**한다. 어댑터에서 추가 수 == 예산을 검사하고 아니면 실패해야 한다.
   - 합성 이벤트에는 결정적인 event_id를 붙인다. `adjacent`는 앵커보다 1ms 앞에 찍으므로, 동시각 충돌은 `(time_ms, event_id)` 정렬로 순서를 고정한다.
   - 입력은 eligible 사용자의 편집 전 양성 이벤트만 넘겨야 이웃과 삽입 아이템이 공통 vocabulary 안에 머문다.
5. **예산 충족 시험(학습 아님).** 위 설정으로 [coserec_feasibility_check.py](coserec_feasibility_check.py)를 돌린 결과, N=488,927 기준 예산 24,446건을 모두 삽입했다. 삭제 0, 기존 음성 쌍 삽입 0, vocabulary 밖 아이템 0, 사용자 학습 시간 범위 밖 타임스탬프 0이었다. 금지 쌍 없이 돌리면 같은 예산 중 **1,958건(8.0%)이 train에서 이미 is_click=0으로 관측된 쌍**에 들어간다. 이 시험은 개별 분할·평가기·편집 파일을 만들지 않았고 결과 해시를 확정하지 않는다. 공식 편집 train은 A의 공통 apply_methods가 만든다.
6. **CPU SASRec 속도.** Baby Products에서 CE 손실 SASRec은 glibc malloc 때문에 커널 시간이 약 30%였고, jemalloc(`MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`)으로 epoch당 20~22분이 13.5~15분이 됐다. 결과 수치는 같았다. Pure의 어휘는 약 7,000개로 Baby(36,013개)보다 작아 영향은 줄겠지만, 실행 환경 기록에 포함할 예정이다.

## 학습 전에 확인할 것

1. A의 Pure 전용 prepare/apply_methods/run_experiments와 실제 명령.
2. L의 독립 검증과 `ready=true` protocol-lock.
3. lock의 실행 코드 커밋, resolved config, split·ID mapping·원본/편집 train 해시를 로컬에서 재현.
4. coserec 편집 train의 manifest가 insert-only(`sub_frac=0`, 삭제 0, 실제 추가 = 예산)이고 해시가 lock 및 세션 F와 같은지.
5. `--shard J --dry-run`이 coserec SASRec 정확히 1개인지와 같은 머신에 다른 큐가 없는지.

## 2026-11-15 A의 공통 구현·draft lock 재현 결과

A가 공통 실행기와 draft lock(`ready=false`, 코드 커밋 `667d3ea`)을 올렸다. 이 머신에서 `prepare.py`와 `apply_methods.py`를 그대로 실행해 재현했다. 상세는 [lock-reproduction.json](lock-reproduction.json). 학습은 시작하지 않았다.

- 코드·입력 해시와 두 서명이 lock과 같다. `train.csv` `549f8a3f…`, `forbidden_pairs.csv` `891df567…`. 편집 6종의 `edited_sha256`이 모두 lock과 일치한다.
- **coserec 편집(`407fefd6…`):** insert-only, `sub_frac=0`, top_n 20, history_length 가중, adjacent. 예산 24,446건을 모두 추가했고 삭제 0, 빈 이력 사용자 0, 미래 입력 0이다. 편집 전 N=488,927(양성 2개 이상 사용자 기준)이라 내가 예비 점검에서 짚은 모호함은 A가 이 정의로 정했다.
- `run_experiments.py --shard J --dry-run`은 coserec × SASRec 정확히 1개다. 큐는 `--shard all`을 거부한다.
- 같은 기법의 편집은 세 백본이 공유하는 하나의 `apply_methods` 산출물이다. F와 해시가 같은지는 F가 같은 lock으로 재현해 제출할 때 대조한다.

### 학습을 막는 항목

1. **L의 독립 검증이 없다.** `reviews/session_L.json`이 없고 lock은 `ready=false`다. 큐는 이 상태에서 전체 학습을 거부한다.
2. **torch 빌드 불일치.** lock은 `torch==2.15.0+cpu`인데 이 머신은 PyPI의 `2.15.0`(`__version__`은 `2.15.0+cu132`, CUDA 없음)이다. `verify()`가 패키지 버전을 정확히 비교해서, `ready=true`가 되어도 이 머신에서는 큐가 시작되지 않는다. `requirements.txt`가 쓰는 `download.pytorch.org`는 이 환경의 네트워크 정책이 403으로 막는다(Baby Products 때와 같다). 해결 방법은 둘 중 하나다.
   - 이 환경에서 `download.pytorch.org`를 허용해 `+cpu` 휠을 설치한다.
   - A가 패키지 비교를 공개 버전(`2.15.0`)으로 낮춰 lock을 다시 발행한다. 이 경우 L 재검증이 필요하다.
   - 어느 쪽이든 CUDA 빌드 휠과 `+cpu` 휠이 CPU에서 비트 단위로 같은 결과를 내는지는 확인하지 못했다.
