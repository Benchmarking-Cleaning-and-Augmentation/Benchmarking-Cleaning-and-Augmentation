# KuaiRand-Pure · 세션 L 독립 검증 (pure-v1)

L이 A의 공통 구현을 A와 **별도 머신**에서, A의 테스트가 아닌 **L이 직접 만든 기준과 손계산**으로 검증한 기록이다. 결론은 `reviews/session_L.json`에 있고, 그 파일의 불리언은 아래 결과 파일에서 계산한다(손으로 쓰지 않는다).

**결과: 통과.** 검증 중 A의 코드에서 결함 두 개를 찾아 고쳤고, 그에 따라 draft lock을 두 번 다시 만들었다. 검증한 코드·입력 서명은 `reviews/session_L.json`의 `code_signature` / `inputs_signature`이며 현재 draft lock과 같다. lock의 `ready`는 **A가** 이 리뷰를 확인한 뒤 발행한다. 최종 학습은 시작하지 않았다.

## 찾은 문제와 처리

| # | 내용 | 영향 | 처리 |
|---|---|---|---|
| 1 | `run_experiments.py`가 `/sys/fs/cgroup/cpu.max`, `memory.max`를 무조건 읽는다. cgroup v1 호스트(세션 I, L의 머신)에는 없다. | `ready=true` 이후 첫 run 직전에 `FileNotFoundError`로 큐가 죽는다. 지금은 lock 검사가 먼저 거부해 가려져 있었다. | 세션 I가 발견, L이 같은 호스트에서 재현. 읽을 수 없으면 `unavailable`로 기록하고 v1 파일도 읽도록 수정(`320bed4`). 학습·평가 코드는 그대로. |
| 2 | `evaluation.auc()`가 float32 점수로 `scipy.stats.rankdata`를 호출한다. scipy 1.18은 입력 dtype을 유지해 순위 합(valid 약 1.7e9, random_test 약 1e11)을 float32로 더한다. | 노출 pooled AUC와 tab별 AUC가 정확한 값과 최대 약 4e-8 어긋난다. 모델 선택에 쓰는 **사용자 가중 AUC는 float64 순위라 영향 없음**(체크포인트 선택은 수정 전후 동일). | L이 run이 내보낸 점수로 AUC를 다시 계산하다 발견. 점수를 float64로 변환(`86fe0d8`). 새 검사는 수정 전 코드에서 2.8e-8 오차로 실패하고 수정 후 통과한다. |
| 3 | 인기도 head를 "상위 20%"로만 적었다. A의 구현은 `round(0.2·n)`=1,417개(7,083개 중). floor는 1,416개. | 경계 빈도 74에 17개 아이템이 동점이라 head가 한 개 다르다. | 동작은 그대로 두고 PROTOCOL.md r2에 규칙을 명시했다. |

L 자신의 실수도 한 건 있었다. 첫 실행에서 "라벨이 0과 1 모두 있는 쌍"이 L 기준 10,174, A 10,150으로 달랐다. L의 기준이 전체 사용자 기준이었고 A는 평가 대상(eligible 사용자·vocabulary)으로 제한했기 때문이다(차이 24쌍은 eligible이 아닌 사용자). 금지 쌍 합집합 해시는 처음부터 일치했다. 기준을 같은 범위로 고쳤다.

## 검증한 것과 결과

| 영역 | 파일 | 결과 |
|---|---|---|
| 원본과 기준값: 분할, 시간 경계, eligible·vocabulary, warm 분모, 금지 쌍, SASRec 이력, 인기도를 원본 CSV에서 A의 코드 없이 계산 | [reference_checks.py](reference_checks.py) → [reference.json](reference.json) | — |
| A가 만든 데이터·6종 편집과 기준값 대조 | [compare_with_A.py](compare_with_A.py) → [data_comparison.json](data_comparison.json) | **74/74** |
| train-only 편집, 평가 함수 손계산·실데이터, 인기 지표, 빈 이력, SASRec 이력, 큐·lock | [independence_checks.py](independence_checks.py), [metric_cases.py](metric_cases.py) → [independence_checks.json](independence_checks.json) | **46/46** |
| 실행 산출물 재검증(점수 export, 체크포인트 복원, top-50): SASRec glibc / SASRec jemalloc / BPR | [smoke_review.py](smoke_review.py) → `smoke_review_*.json` | **19/19** 각각 |
| 할당기 비교 | [allocator_comparison.json](allocator_comparison.json) | 산출물 전부 동일 |

핵심만 추리면 다음과 같다.

- **재현:** 이 머신에서 `prepare.py`와 `apply_methods.py`를 공식 archive(MD5 일치)부터 다시 실행해 lock의 데이터 13개·편집 13개 파일 SHA-256이 모두 같았다. 패키지 5개도 lock과 같다(`torch 2.15.0+cpu`).
- **기준값 일치:** eligible 사용자 23,655명, vocabulary 7,083개, 예산 N=488,927, 편집 24,446건, 검증·테스트 warm 이벤트와 이벤트 집합 해시, AUC 지원 수, 금지 쌍 해시, 고정 SASRec 이력 해시가 L이 원본에서 직접 계산한 값과 같다.
- **train-only:** 검증·테스트 파일의 라벨을 뒤집고 아이템·행 순서를 섞어 `train_only/`와 6종 편집을 다시 만들었더니 바이트 단위로 같았다. 편집·모델 코드에 검증/테스트 소스 이름이 없다.
- **평가:** AUC 동점·단일 클래스·가중치·후보 순위·K보다 작은 후보·반복 노출 any-positive를 손으로 계산한 사례 11개가 A의 평가와 일치한다. 실제 검증 집합에서 scikit-learn과, 실제 사용자 4,000명의 후보 Recall/NDCG@10/20/50은 쌍 계산 기준과 일치한다. 인기 지표는 쌍별 차이 Gini와 단순 계수로 확인했다.
- **빈 이력:** pruning으로 이력이 사라지는 사용자가 random_drop 3명, uniform_prune 2명(baseline은 0)임을 확인했다. 이들의 점수는 모두 0이고 top-50은 item_id 1..50이며 평가 파일은 모든 조건에서 같은 해시다.
- **SASRec:** 한 사용자의 벡터가 단독일 때와 패딩된 배치 안에서 같다. 이력은 train 양성의 마지막 50개이고, 평가 라벨을 뒤집고 행을 섞어도 점수가 비트 단위로 같다. RecBole SASRec은 길이 0 입력에서 실패하며 점수 계산은 빈 이력을 호출하지 않는다.
- **큐·lock:** A–L dry-run은 18개 유일 조합(A–F 2개, G–L 1개). `ready=false`, 변조된 편집·코드 해시, 같은 머신의 두 번째 큐, `train.py` 직접 실행이 모두 거부된다. L의 dry-run은 baseline × SASRec 1개다.
- **SASRec 실데이터 smoke(2 epoch, 최종 결과 아님):** exit 0, 최적 체크포인트 복원, 세 소스 점수 export, top-50, 평가 완료. 새 프로세스에서 `best.pth`를 복원하면 export한 검증 점수 81,957개가 비트 단위로 같다. export 점수로 다시 센 GAUC와 정확한 정수 계산 pooled AUC가 평가 코드와 같다.
- **BPR smoke:** 2 epoch 검증 GAUC `0.5730355774547696`이 A 머신의 smoke 값과 소수점 끝자리까지 같다.

## 할당기(jemalloc)

SASRec에서 glibc malloc은 10초에 page fault 약 296만 회, 커널(sys) 시간 약 19%였다. jemalloc(`LD_PRELOAD=libjemalloc.so.2`, `MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`)에서는 20초에 2,042회, sys 0초다.

- glibc와 jemalloc의 두 smoke에서 **점수 export 3개, top-50, 체크포인트 SHA-256, 모든 epoch의 손실과 GAUC가 동일**하다. 할당기는 결과를 바꾸지 않는다.
- 부하 없는 epoch 2 기준 glibc 586초, jemalloc 485초(약 17% 단축). jemalloc의 epoch 1(708초)은 L이 다른 검증을 병행해 느려졌으므로 비교에 쓰지 않았다.
- 최종 run에서 쓸지는 실행자의 선택이다. 쓰면 PROTOCOL 5절대로 `environment.json`의 `allocator_env`에 기록된다.
- 시간 감각: SASRec은 epoch당 약 490~590초, 검증은 약 10초, 최대 RSS 약 3.5GiB다. 조기 종료까지 몇 epoch가 걸릴지는 모른다(첫 검증은 항상 개선이므로 가장 빨라도 epoch 30에서 멈춘다. 그 경우 약 4.0~4.9시간).

## Pure가 불완전한 시청 이력이라는 한계

Pure는 후보 풀 7,583개 영상으로 로그를 제한했고 풀 밖의 시청은 제거되어 있다. 따라서 SASRec이 읽는 이력은 사용자의 실제 시청 이력이 아니라 **풀 안에서 일부만 관측된 이력**이다. 이 실험의 SASRec 결과는 "완전한 장기 시퀀스" 또는 "산업 전체 카탈로그"에 대한 결과가 아니다. 실제 데이터에서의 크기는 다음과 같다.

- 학습 기간은 일반 로그 9일(20220409–20220417)이다. 사용자 25,887명 중 양성 클릭이 있는 사용자는 25,054명이고, 833명은 양성이 0개, 1,399명은 1개라 SASRec 학습과 고정 이력을 만들 수 없어 제외했다. 공통 eligible은 23,655명이다.
- eligible 사용자의 고정 이력 길이는 중앙값 15, 4분위 7–28, 최대 50이다. 1,794명(7.6%)만 50개로 잘렸다. 대부분의 이력이 짧고 불완전하다.
- 이력은 4/17에서 끝난다. 검증은 4/18–4/21이고 일반 테스트는 5/08까지, 즉 이력 종료 후 최대 약 3주가 지난 노출을 같은 이력으로 점수 낸다. valid/test의 행동은 이력에 추가하지 않는다(프로토콜).
- vocabulary는 7,083개로 풀(7,583개)보다 500개 적다. 무작위 노출 테스트는 이 아이템의 노출 72,426건(6.1%)과 eligible이 아닌 사용자 111,870건(9.4%)이 warm 분모에서 빠져 **1,186,059건 중 1,001,763건(15.5% 제외)**만 평가한다. 일반 테스트는 8.3%, 검증은 4.6% 제외된다. 결과는 warm 사용자·아이템에 대한 것이다.
- 평가 지원: 검증 GAUC 9,743명·64,141건, 일반 테스트 18,940명·257,169건, 무작위 테스트 19,800명·935,934건. 반복 노출은 일반 테스트 8,051건, 무작위 테스트 24건이다.
- `is_click` 양성률은 일반 노출 약 45%, 무작위 노출 약 18%이고 tab별 의미가 달라 일반·무작위 성능 차이를 인과 효과로 해석할 수 없다(프로토콜 1절).

## 시간 경계 (PROTOCOL r1을 L이 재확인)

원본 `date`는 `time_ms`의 Asia/Shanghai 날짜와 99.2% 일치하고, 불일치는 23시대 이벤트가 다음 날로 올라간 경우다(초기 일반 9,210건, 후기 일반 2,716건, 무작위 8,627건, A의 수치와 정확히 같다). 원본 date로 분할하므로 train 쪽 1,335건(양성 624건)이 첫 검증 이벤트보다 늦은 `time_ms`를 가진다. **같은 사용자 안에서는 0건**이라 사용자 단위 미래 누출은 없고, 사용자 간 협업 신호에는 train/valid 전역 구간이 약 48분(2,875,776ms), valid/일반 테스트 구간이 약 59분(3,561,685ms) 겹친다. 이 때문에 전역 timestamp 구간이 엄격히 분리됐다고 표현하지 않는다.

## 이번에 검증하지 못한 것

- **최종 run 전체:** 300 epoch·조기 종료 동작, 최종 지표. 최종 run은 시작하지 않았다.
- **LightGCN smoke:** 이 머신에서 LightGCN 2 epoch smoke를 실행하려 했으나 실행 승인이 거부되어 하지 못했다. LightGCN의 체크포인트 복원·평가는 A의 smoke와 A의 체크포인트 왕복 테스트로만 덮인다. BPR과 SASRec은 L이 이 머신에서 독립적으로 확인했다.
- **BPR·LightGCN의 장시간 학습 안정성**, 그리고 CUDA 빌드와 CPU 빌드의 수치 동일성(L은 lock대로 `+cpu` 빌드만 사용했다).
- 같은 이벤트 중복 행: 일반 초기 로그에 모든 열이 같은 행이 15,609건 있다. 프로토콜은 자연 반복을 보존하라고 하므로 제거하지 않았고 이벤트로 센다.

## 재현

```bash
python -m venv .venv-pure && . .venv-pure/bin/activate
pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu   # 호스트 download.pytorch.org, download-r2.pytorch.org 허용 필요
pip install numpy==2.5.4 pandas==3.1.1 scipy==1.18.1 pytest==9.2.0 scikit-learn tqdm pyyaml colorlog colorama tensorboard texttable
pip install --no-deps recbole==1.2.1
python experiments/kuairand_pure/prepare.py --archive data/raw/kuairand/KuaiRand-Pure.tar.gz
python experiments/kuairand_pure/apply_methods.py
V=experiments/kuairand_pure/verification/session_L
python $V/reference_checks.py --raw data/raw/kuairand/KuaiRand-Pure/data --out $V/reference.json
python $V/compare_with_A.py --reference $V/reference.json --out $V/data_comparison.json
python $V/independence_checks.py --out $V/independence_checks.json
python experiments/kuairand_pure/train.py --model SASRec --method baseline --run <dir> --smoke
python $V/smoke_review.py --run <dir> --model SASRec --out $V/smoke_review_SASRec_<tag>.json
python $V/write_review.py
```
