# B · KuaiRand-Pure random_drop × BPR · seeds 1/2/3

현재 사용자 지시는 **Pure의 BPR만** 실행하는 것이다. 학습 seed 1·2·3 총 3회이며 LightGCN, SASRec, Baby Products는 이 큐에서 실행하지 않는다. Baby 추가 seed는 다른 세션에 이관했다. `run_baby_seed.py`는 전달한 기존 독립 스크립트로만 보존한다.

## 실행과 seed 범위

```bash
.venv/bin/python experiments/kuairand_pure/extension_B/run_batch.py --dry-run
.venv/bin/python experiments/kuairand_pure/extension_B/run_batch.py
```

Pure s1 → s2 → s3 순차 큐다. L/H/C의 추가-seed runner와 동일하게 모델 초기화·negative sampler의 학습 RNG만 변경하고 random_drop 편집은 canonical seed-1 입력으로 고정한다. 세 가지 seed만 바꿔 고정 편집에서의 학습 변동을 측정하며 편집 표본까지 바꾼 실험과 구분한다.

- seed 1: 원래 shared train.execute를 동일 모델/config/입력으로 실행, 작은 결과는 `results/session_B/`.
- seed 2·3: 공통 L 확장과 같은 seed config·manifest·metrics label 교체만 사용. 작은 결과는 `results/extension_B/`, 별도 runtime run 이름.
- `equivalence.json`: BPR seed 1의 2-epoch smoke에서 원래 실행과 확장의 loss, validation GAUC, 모든 지표, 이벤트별 점수, top50, checkpoint 및 seed label 관련 12개 검사가 통과했다. smoke는 최종 결과가 아니며 이 어댑터가 L 리뷰의 원래 서명 대상이라고 주장하지 않는다.
- 최적 checkpoint 복원, 일반·무작위 노출 점수 생성, 평가까지 성공한 경우에만 completed다. 완료 후 Pure 결과 두 디렉터리만 커밋·푸시한다. 가중치·점수 원본은 runtime에 보존하고 별도 업로드 전 not_uploaded다.

## 사용자 결정에 따른 검사 범위

기존 전체 lock은 B가 쓰지 않는 CoSeRec 편집까지 비교하여 B의 모든 학습을 차단했다. 이 머신에서는 CoSeRec 입력이 다른 해시로 생성되지만 **원본·split·mapping·평가·인기도 13개 파일, random_drop CSV/manifest, 공통 코드와 패키지는 모두 일치**한다.

사용자는 이 CoSeRec 검사 때문에 기다리지 말고 다른 세션의 실행 코드를 참고해 진행하도록 지시했다. 따라서 `verify_assignment.py`는 다음만 엄격하게 검사한다.

1. 원래 lock의 ready=true, L의 독립 검증과 리뷰 파일·코드/입력 서명.
2. 현재 공통 코드와 패키지가 원래 lock과 일치하고 고정 코드가 실제 커밋에 있는지.
3. 모든 공통 데이터·분할·ID mapping·평가 파일의 정확한 일치.
4. B가 사용하는 random_drop 편집 CSV·manifest와 aggregate manifest의 random_drop 항목 일치.

관련 없는 편집 불일치는 실패 조건에서 제외하고 실제값과 기대값을 run provenance에 기록한다. 원래 lock·공통 소스·데이터 파일은 바꾸지 않으며 전체 6종 편집 검사를 통과했다고 표현하지 않는다. B 실제 입력이 달라지면 이 검사는 여전히 실행을 거부한다.

`inputs_signature`는 실제 B 입력에 한정한 signature이고 `parent_inputs_signature`는 원래 전체 lock을 가리킨다. 기록은 `runs/kuairand_pure/pure-v1/B-assignment-verification.json`과 run manifest의 verification_scope를 따른다.

## 상태와 중단

`runs/kuairand_pure/session_B_batch/status.json` 및 queue.log.txt를 확인한다. 한 머신 한 큐의 flock을 유지한다. 검증·학습·평가 오류가 나면 후속 seed를 시작하지 않는다. 이미 completed인 run은 산출물 해시를 확인한 뒤 재사용한다. 무한 대기를 기본 실행으로 사용하지 않는다.
