# KuaiRand-Pure · A–L 세션 실행 계획

2026-11-15 결정. Amazon Baby Products와 분리한 새 실험이다. **Pure 전용 공통 실행기를 구현했다. 독립 L 검증과 ready lock 전에는 최종 학습을 시작하지 않는다.** 기존 `experiments/baby_products/run_experiments.py`는 Baby Products 경로·평가를 사용하므로 Pure용으로 실행하면 안 된다. 이 문서 배포는 새 세션 생성이나 학습 기동을 의미하지 않는다.

기계 판독 배분은 [plan.json](plan.json), 공통 실험 규칙은 [PROTOCOL.md](PROTOCOL.md), 각 세션에 복사할 지시문은 [NEW_SESSION.md](NEW_SESSION.md)에 있다.

## 배분 · 총 18회

| 세션 | 기법 | 백본 | 학습 수 | 추가 책임 |
|---|---|---|---:|---|
| A | baseline | BPR, LightGCN | 2 | 공통 prepare/편집/학습/평가/큐 구현과 protocol-lock 발행. baseline 2회. |
| B | random_drop | BPR, LightGCN | 2 | random_drop 2회. 마지막에 A–L 결과 18개 수집·중복/해시/평가 분모 점검. |
| C | random_add | BPR, LightGCN | 2 | random_add 2회. 합성 양성의 학습 범위·예산·시간 범위 점검. |
| D | repeat_add | BPR, LightGCN | 2 | repeat_add 2회. 기존 이벤트 복제와 실제 반복 시청을 구분해 기록. |
| E | uniform_prune | BPR, LightGCN | 2 | uniform_prune 2회. random_drop과 같은 균등 삭제 분포임을 명시. |
| F | coserec | BPR, LightGCN | 2 | CoSeRec insert-only 2회. sub_frac=0 및 실제 추가 예산 점검. |
| G | uniform_prune | SASRec | 1 | uniform_prune SASRec 1회. pruning으로 빈 이력이 생겨도 평가 분모 유지 검증. |
| H | repeat_add | SASRec | 1 | repeat_add SASRec 1회. 연속 복제의 쉬운 다음 아이템 예측 효과를 별도 명시. |
| I | random_add | SASRec | 1 | random_add SASRec 1회. 합성 타임스탬프와 label 입력 누출 점검. |
| J | coserec | SASRec | 1 | CoSeRec insert-only SASRec 1회. F와 편집 train 해시 일치 확인. |
| K | random_drop | SASRec | 1 | random_drop SASRec 1회. B와 편집 train 해시 일치 확인. |
| L | baseline | SASRec | 1 | SASRec 공통 어댑터·고정 이력·패딩/빈 이력·평가 손검산을 A와 독립 점검하고 baseline SASRec 1회. |

기존 A–L의 기법·백본 배정을 유지한다. `uniform_augmentation`은 random_add와 같으므로 추가 학습하지 않는다. random_drop과 uniform_prune은 동일한 균등 삭제 분포의 다른 구현이며 서로 다른 정제 원리로 주장하지 않는다. LLaRD·LLMRec은 이번 배분에 없다. seed 1 단일 실행이므로 seed 간 유의성을 주장하지 않는다.

## 진행 순서

1. **A: 공통 구현 준비.** Pure 전용 데이터 변환·고정 vocabulary·편집 어댑터·노출 평가기·학습 큐를 `experiments/kuairand_pure/` 아래 구현한다. 기존 Baby 출력·완료 결과를 보존한다. 실데이터 한 번 로딩과 짧은 smoke 실행으로 메모리·초/epoch·평가 시간을 측정한다. smoke는 최종 결과에 넣지 않는다.
2. **L: 독립 검증.** 작은 손계산 사례와 실제 준비 데이터의 분모·라벨·시간 경계, SASRec 이력 및 cold-history 처리를 검증한다. 공통 코드 수정은 A와 조율하여 단일 버전에 반영한다.
3. **B–K: 준비를 병행.** 하드웨어·기존 프로세스·데이터 다운로드 가능 여부를 확인하고 담당 기법을 검토한다. 공통 구현 전에는 개인별 split/평가기나 별도의 전체 학습을 만들지 않는다. 필요 수정은 세션별 제안 파일로 남긴다.
4. **A: 실행 버전 고정.** L 점검 후 프로토콜, 원본·분할·ID mapping·편집 6종 해시, config와 코드 커밋을 lock 파일에 기록하고 `ready=true`로 발행한다. 예상 실행기 dry-run은 A–F 각각 2개, G–L 각각 1개이며 전체 18개가 중복 없이 나와야 한다.
5. **각 세션: 담당만 학습.** 정확히 같은 lock/코드/입력 해시를 재현한 뒤 한 머신 한 큐, 모델은 순차 실행한다. BPR/LightGCN 세션은 둘 다 담당한다. 12세션의 메모리가 하나로 합쳐지는 것은 아니다.
6. **B: 결과 수집.** A–L의 18개 결과와 평가 지원 수, 코드/config/data 해시를 검증해 집계한다. 중단·실패·미실행을 completed로 처리하지 않는다.

## 구현할 실행 인터페이스

다음 Pure 전용 인터페이스를 구현했다. 설치·준비·검증·실행과 L 인수 방법은 [IMPLEMENTATION.md](IMPLEMENTATION.md), 현재 상태는 [SESSION_A_STATUS.json](SESSION_A_STATUS.json)을 따른다.

```text
experiments/kuairand_pure/prepare.py
experiments/kuairand_pure/apply_methods.py
experiments/kuairand_pure/run_experiments.py --shard A --dry-run
experiments/kuairand_pure/run_experiments.py --shard A --device cpu
experiments/kuairand_pure/audit_results.py
```

학습 큐는 [plan.json](plan.json)의 sessions를 읽고 고정된 프로토콜과 lock을 검사해야 한다. 실수로 기존 Baby 큐를 재실행하거나 `--shard all`로 한 머신에 18개를 기동하지 않는다. 실제 명령은 IMPLEMENTATION.md에 있다. smoke는 별도 결과이며 최종 학습 완료와 구분한다.

## 자료와 해석

- [KuaiRand 공식 설명](https://kuairand.com/): Pure의 일반 로그 1,436,609건, 무작위 로그 1,186,059건. 27,285명, 무작위 후보 풀 7,583개(일반 로그는 7,551개). 노출 건수이며 모두 양성이 아니다.
- [공식 배포](https://zenodo.org/records/10439422): 압축 약 47.4MB, 해제 후 약 194MB. 크기만으로 메모리 피크나 전체 실행 시간을 보장하지 않는다.
- Pure는 후보 풀 밖의 행동을 제거했으므로 SASRec 결과는 **불완전한 시청 이력 조건**이다. 완전한 장기 시퀀스 또는 산업 전체 카탈로그 검증으로 표현하지 않는다.
- 노출 반응 평가와 전체 후보 추천 집중도는 별도 지표다. 랜덤 노출 로그의 관측되지 않은 모든 쌍을 음성으로 만들거나, 평가 라벨을 이용해 증강 후보를 고르면 실험 목적이 바뀐다.
