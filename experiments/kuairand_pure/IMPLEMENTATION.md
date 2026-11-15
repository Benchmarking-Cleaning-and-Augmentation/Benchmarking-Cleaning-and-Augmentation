# Pure A 공통 구현과 L 검증 인수

상태는 [SESSION_A_STATUS.json](SESSION_A_STATUS.json)과 `protocol-lock.json`을 본다. **구현/실데이터 smoke와 최종 학습은 구분한다.** L의 독립 검증 전 전체 학습은 차단된다. A의 자체 pytest 결과는 L의 검증으로 대체하지 않는다.

## 설치와 준비

저장소 루트, Python 3.12에서 실행한다. 기존 venv의 고정 버전이 맞으면 그대로 쓴다. Baby 전용 스크립트를 실행하지 않는다.

```bash
python -m pip install -r experiments/kuairand_pure/requirements.txt
mkdir -p data/raw/kuairand_pure
curl -L --fail --retry 2 'https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz?download=1' -o data/raw/kuairand_pure/KuaiRand-Pure.tar.gz
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python experiments/kuairand_pure/prepare.py --archive data/raw/kuairand_pure/KuaiRand-Pure.tar.gz
python experiments/kuairand_pure/apply_methods.py
python experiments/kuairand_pure/validate_data.py --out runs/kuairand_pure/pure-v1/local-data-audit.json
python -m pytest experiments/kuairand_pure/checks -q
python experiments/kuairand_pure/run_experiments.py --shard A --dry-run
```

`runs/kuairand_pure/pure-v1/data/train_only/`만 편집 어댑터에 전달한다. 데이터 준비는 미래 평가 파일을 읽지만 ID mapping과 인기도, N 및 편집 입력은 train만으로 만든다. `validate_data.py`의 미래 pair 중복은 편집 완료 후 감사 수치이며 후보 제외에 사용하지 않는다.

## 코드 구성

- `prepare.py`: MD5/gzip/tar/header, 원본 SHA, date 분할, warm 대상, 고정 1-based ID mapping, train 음성 금지 쌍, 원본 인기도. 0은 padding으로 예약한다. source event_id의 행 번호는 헤더를 제외한 1-based이며 9자리로 고정한다.
- `apply_methods.py`: 6종 train-only 편집. baseline=0, 나머지 floor(5% N); 정확한 이벤트 추가/삭제 수를 검증한다. random_drop과 uniform_prune은 같은 분포의 별도 표본이다. random_add는 사용자/아이템 균등 제안 후 reject하며, coserec는 history_length 가중 사용자·binary cooccurrence cosine top20·adjacent insert-only다. 미래 정보는 입력하지 않는다.
- `models.py`: RecBole BPR/LightGCN/SASRec 모델, 공통 vocabulary, binary 그래프, 모든 train prefix의 CE 학습 예제, train-cutoff 평가 이력, 빈 이력 0점 fallback.
- `train.py`: Adam, 원본 config의 모델 설정, uniform negative sampling(편집 train 양성 쌍 제외), strict GAUC checkpoint 선택, 복원 검증, 노출 점수·top50 export·평가. BPR의 RecBole loss는 `reg_weight`를 사용하지 않는다. LightGCN은 batch마다 원본 구현처럼 전 그래프를 전파한다.
- `evaluation.py`: 이벤트 pooled/weighted/macro AUC와 지원 수, tab별 AUC, unique 노출 후보의 any-positive Recall/NDCG, vocabulary 전체 top50 인기 지표, standard/random 공통 사용자 평가. train seen mask를 사용하지 않는다. 인기도와 head는 편집 전 양성 이벤트 빈도 기준이다.
- `protocol_lock.py`: 코드/config/프로토콜/plan/requirements, 원본·분할·mapping·6종 편집, 패키지 버전과 L 검증을 고정하고 변경을 차단한다.
- `run_experiments.py`: plan 기반 shard별 순차 큐, 한 머신 한 큐 flock, 범위를 벗어난 all 실행 금지, lock 검사, 단계별 상태, 작은 Git 결과 복사. 완료한 run의 산출물 해시도 재검사한다.
- `audit_results.py`: 18개 예상 조합과 제출 상태·프로비넌스·지원 수 감사. 미제출 결과를 completed로 계산하지 않는다.

## L의 독립 검증

1. 위 준비/테스트를 독립 머신에서 실행해 draft lock의 `inputs_signature`와 코드 서명을 재현한다. 고정 SHA와 `validation/data-audit.json` 지원 수를 대조한다.
2. A 테스트만 실행하지 말고 AUC 동점·클래스 결측·가중치, candidate repeat any-positive·tie·K보다 작은 후보, 인기 분모를 별도 손계산한다. `checks/test_pure_contract.py`는 A의 검산 사례다.
3. 검증/테스트의 item_id·라벨·순서를 바꿔도 train과 6종 편집, SASRec 입력 이력이 그대로인지 확인한다. eval history에 미래 정답을 추가하는 코드가 없어야 한다.
4. 실제 pruning 빈 사용자 random_drop=3명, uniform_prune=2명의 평가 지원 수가 그대로이고 모든 점수=0, 순위 동점 item_id 오름차순인지 검증한다. vocabulary는 조건별 active 아이템 수가 아니라 항상 7,083개다.
5. 원본 date와 timestamp 불일치 및 경계 겹침은 PROTOCOL r1대로 보고하고, 동일 사용자 시간 역전과 라벨 제외 수를 확인한다.
6. `results/smoke_A/`의 checkpoint 복원·점수 export·평가 성공과 메모리/시간을 확인한다. 필요 시 `--shard A --smoke`로 독립 재현한다. smoke는 2 epoch이고 최종 결과에 합치지 않는다.
7. ready=false, 입력·코드 변조, 같은 머신 중복 큐가 거부되는지와 전체 dry-run의 18개 유일 조합을 검증한다.

통과한 L이 `experiments/kuairand_pure/reviews/session_L.json`을 작성·커밋·푸시한다. **A가 이 파일을 대신 작성해 독립 검증으로 표시하지 않는다.** 형식:

```json
{
  "reviewer_session": "L",
  "independent": true,
  "passed": true,
  "code_signature": "protocol-lock.json 값",
  "inputs_signature": "protocol-lock.json 값",
  "checks": {
    "auc_hand_calculation": true,
    "candidate_ranking": true,
    "fixed_sasrec_history": true,
    "empty_history": true,
    "train_only_editing": true,
    "real_data_support": true,
    "checkpoint_restore": true,
    "queue_and_lock": true
  },
  "evidence": ["본인 손검산/실데이터 검증 파일의 저장소 상대 경로"]
}
```

A가 L 결과를 통합하고 동일 코드/데이터임을 검사한 뒤 발행한다. lock은 실행 코드 커밋과 별도 커밋이며, 실행 코드를 고쳤다면 새 코드 커밋에 대한 draft와 L 재검증이 필요하다.

```bash
python experiments/kuairand_pure/protocol_lock.py publish
python experiments/kuairand_pure/protocol_lock.py verify
python experiments/kuairand_pure/run_experiments.py --shard A --device cpu
```

다른 세션은 `--shard`에 자기 문자만 넣는다. 같은 머신에서는 순차 실행하며 다른 shard를 대신 실행하지 않는다. raw CSV·점수·가중치는 runtime에, 작은 지표/manifest/로그/상태는 `results/session_<문자>/`에 남긴다. 가중치는 업로드 확인 전 `not_uploaded`다.
