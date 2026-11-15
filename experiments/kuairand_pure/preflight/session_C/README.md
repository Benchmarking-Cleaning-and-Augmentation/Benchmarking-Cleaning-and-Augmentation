# Pure 세션 C · 실행 전 준비와 random_add 검토

상태: **L의 독립 검증과 `ready=true` protocol-lock 대기**. random_add × BPR·LightGCN 두 run은 시작하지 않았다. 기존 Baby Products 작업·결과는 변경하지 않았다. 이 폴더의 수치는 최종 결과가 아니다.

- 독립 머신: CPU 4코어(Intel Xeon 2.10GHz), 메모리 15GiB, 디스크 여유 약 18GiB, GPU 없음. 학습 프로세스 없음.
- 공식 archive MD5(`0820331067a3784d9691136f772b35a7`) 일치. 원본은 `data/raw/kuairand_pure/`(Git 제외).
- A의 `prepare.py`(23초)와 `apply_methods.py`(29초)를 이 머신에서 실행해 draft lock과 비교했다. **코드, 입력(원본·분할·ID mapping·6종 편집 train) 해시와 서명이 모두 일치**한다. `verify(require_ready=True)`는 의도대로 `ready=false`를 거부한다. 순수 pytest 19개 통과, `--shard C --dry-run`은 정확히 random_add BPR·LightGCN 2개이며 `training_started=false`.

## 환경 문제: torch 버전 문자열

lock과 `requirements.txt`는 `torch==2.15.0+cpu`를 고정한다. 기존 venv의 PyPI 빌드는 `2.15.0`이라 `lock packages mismatch`로 학습이 막힌다. `+cpu` 빌드는 `download.pytorch.org`와 `download-r2.pytorch.org`에만 있어 이 클라우드 환경의 네트워크에서 두 호스트를 허용한 뒤 설치했다. 이후 packages도 일치한다. 같은 PyPI 빌드를 쓰는 다른 세션도 같은 거부를 만난다. 이 환경(개인 환경 `Benchmarking-Cleaning-and-Augmentation`)은 두 호스트 외에 `zenodo.org`, `mcauleylab.ucsd.edu`를 허용한다. `environment.txt`는 설치 후 패키지 목록이다.

## random_add 편집 검토 (담당 책임)

A의 편집 train을 **A의 코드를 쓰지 않고** 원본 로그에서 직접 만든 기준으로 점검했다. 스크립트는 [check_random_add.py](check_random_add.py), 결과는 [random_add_independent_check.json](random_add_independent_check.json). 모두 통과.

| 검사 | 결과 |
|---|---|
| 합성 행 수 = floor(0.05·N), N=488,927 | 24,446 = 24,446 |
| 원본 양성 이벤트 보존(삭제 0) | 누락 0 |
| 합성 사용자가 고정 eligible(23,655명), 아이템이 고정 vocabulary(7,083개) 안 | 위반 0 / 0 |
| 합성 쌍이 train 양성 쌍과 겹침 | 0 |
| 합성 쌍이 **train의 is_click=0 관측 쌍**과 겹침 | **0** |
| 합성 쌍 중복 | 0 |
| 합성 timestamp가 해당 사용자의 train 양성 시간 범위 밖 | 0 |
| 합성 행이 valid/standard_test/random_test 이벤트의 복사 | 0 / 0 / 0 |

- **음성 쌍 제외 규칙이 실제로 필요하다는 증거:** 기존 Baby의 random_add 알고리즘을 같은 데이터에 그대로 적용하면(음성 쌍 미제외) 예산 24,446건 중 **65건(0.27%)**이 train에서 이미 is_click=0으로 관측된 쌍이다. 같은 검사가 이 경우 FAIL을 낸다. 검사기가 규칙 위반을 실제로 잡는다는 확인이다. 세션 J의 CoSeRec에서는 같은 비교가 1,958건(8.0%)이었다.
- **미래 쌍과의 우연한 중복(감사용, 규칙 아님):** 합성 쌍 중 valid 11, standard_test 39, random_test 138쌍이 같은 (user,item)이다. 편집을 고정한 뒤 센 수치이고, 이벤트 복사는 0이다. PROTOCOL.md 4절대로 후보 선택에는 쓰지 않았다.

### 합성 양성의 분포 ([synthetic_profile.json](synthetic_profile.json))

- 사용자 15,254명(64.5%)이 합성 양성을 받는다. 사용자당 평균 1.60, 최대 7. 이력이 10% 넘게 늘어나는 사용자는 7,414명이다.
- 사용자와 아이템을 균등 추출하므로 **꼬리 아이템 쪽으로 치우친다.** 합성의 head(상위 20%) 아이템 비중은 19.6%이고 실제 양성 이벤트는 80.1%다. 합성이 붙은 아이템의 편집 전 양성 수 중앙값은 15, 실제 이벤트 아이템은 276이다. 아이템 6,837개(96.5%)가 받으며 한 아이템 최대 12건.
- 합성 timestamp는 사용자 train 양성의 [최소, 최대] 안이다. 날짜는 20220409–20220417이며 valid 기간으로 넘어가지 않는다. 시간 범위가 0인 사용자(양성이 모두 같은 ms) 18명에게도 합성이 붙고, 편집 후 늘어난 같은 사용자·같은 ms 동점은 30건이다. 정렬은 `(time_ms, event_id)`로 고정되어 결정적이다.
- 합성 이벤트는 `label=1`, `tab=-1`, `is_rand=0`, event_id `synthetic:random_add:s1:*`다. BPR/LightGCN은 timestamp와 tab을 쓰지 않는다.

해석 주의: ARP/head 지표의 변화는 이 꼬리 쪽 치우침에서 나올 수 있으며, 선호 예측 개선과 구분해 보고해야 한다.

## 학습 전에 확인할 것

1. L의 `reviews/session_L.json`과 `ready=true` lock. 현재 `verify()`는 `ready=false`로 거부한다.
2. lock의 코드 커밋(`667d3ea`)과 서명을 재현. 이 머신은 이미 일치.
3. lock이 새 코드 커밋으로 갱신되면 위 비교를 다시 한다.
4. `--shard C --dry-run`이 2개이고 다른 큐가 없는지.
