# B · Pure 3 training seeds → Baby 추가 2 training seeds

2026-11-16 사용자 요청 순서: 세션 B의 random_drop × BPR·LightGCN만 Pure seed 1·2·3을 마친 뒤 Baby Products seed 2·3을 실행한다. Baby seed 1 완료 결과는 재실행하지 않는다. 총 새 학습은 Pure 6회 + Baby 4회다.

## seed 범위와 provenance

현재 공통 L의 `extension_L/run_seed.py`와 동일하게 **모델 학습·negative sampler seed만 변경하고 seed-1 편집 입력은 고정**한다. 데이터 분할·평가 소스·지원 분모·모델 구조·학습 규칙은 고정한다. 이는 서로 다른 편집 표본을 포함한 end-to-end seed 분산이 아니라 고정 편집 입력에 대한 학습 RNG 분산이다. 사용자가 편집 RNG도 변경하도록 정하면 별도 입력 lock/해시를 준비한 뒤 실행해야 한다.

- Pure seed 1: 원래 `run_experiments.py --shard B`를 사용하고 `results/session_B/`에 저장.
- Pure seed 2·3: L 확장과 같은 세 가지 교체(resolved_config RNG seed, 저장 manifest seed, metrics CSV seed)를 적용하되 원래 `train.execute`·모델·평가 함수를 그대로 호출. `results/extension_B/`와 별도 runtime 경로를 사용한다. base lock은 코드·패키지·L 검증·전체 입력까지 원래 verify로 검사한다. 확장 wrapper는 원래 L 리뷰의 서명 대상이라고 주장하지 않는다.
- effective resolved_config와 seed_requested/edit_seed/adapter SHA를 저장해 template config의 원래 seed=1과 실제 학습 seed를 구분한다.
- Baby seed 2·3: 완료된 seed-1 random_drop 입력 해시를 확인하고 고정 학습·평가 스크립트를 새 run 디렉터리에서 호출한다. seed-1 원본 manifest/결과는 수정하지 않는다. 출력 manifest와 지표의 seed는 학습 seed, edit_seed는 1이다.
- `equivalence.json`은 BPR의 동일 seed-1 2-epoch smoke에서 원래 실행과 확장을 비교한 증거다. 최종 학습 결과나 독립 L 리뷰는 아니다.

## 입력 재현 장애물

B의 AMD EPYC 환경에서 공통 prepare/apply_methods 실행 후 **모든 데이터 파일과 random_drop을 포함한 5개 편집 조건은 lock과 일치하지만 CoSeRec 편집 3개 해시가 다르다.** numpy/scipy/pandas/torch/RecBole 버전과 코드는 고정 버전이다. np.argpartition/수치 CPU dispatch 재현 차이를 의심하지만 원인을 확정하지 않았다.

- canonical coserec/train_edited.csv SHA-256: `407fefd66947261367216719fa3c1039f6bd1e20af04094cc1f0252a391f01d5`
- B 기본 환경에서 재생성한 SHA-256: `a7acc95fc2b186b67e07351bc157939e0c53a4111f011a685a6ce0c3e8267d0b`
- NPY_DISABLE_CPU_FEATURES=X86_V3로 재생성한 SHA-256: `50fb30607cdd65da9e3c76ce953e86721aef406fdb2ddf25dae2cd3d6e1faeac`
- 전체 lock이 6종 편집을 모두 검사하므로 B가 쓰지 않는 CoSeRec 불일치도 학습을 차단한다. 해당 검사나 lock을 우회·변조하지 않는다.
- 해결 방법: A/F/J/L 중 canonical 해시를 재현한 머신에서 **원래 coserec/train_edited.csv와 해당 manifest, edits/manifest.json**을 받아 B 로컬의 공통 edits 경로에 넣고 원래 `protocol_lock.py verify`를 통과한다. 또는 A/L이 공통 재현성 수정을 새 lock으로 검증·배포한다. 데이터는 일반 Git 결과 커밋에 넣지 않는다.

`input-reproduction.json`에 실제 파일별 대조 결과를 기록한다. 이 파일은 학습 완료 기록이 아니다.

## 실행

```bash
.venv/bin/python experiments/kuairand_pure/extension_B/run_batch.py --dry-run
.venv/bin/python experiments/kuairand_pure/extension_B/run_batch.py --wait-for-inputs
```

두 번째 명령은 전체 Pure lock verify가 통과할 때까지 대기한 뒤에만 학습한다. 그 후 Pure s1 → s2 → s3 → Baby s2 → s3 순서로 진행하며 각 seed 안에서는 BPR → LightGCN이다. 학습·평가 실패 시 후속 단계는 실행하지 않는다. 이 머신에서 동시에 다른 학습을 실행하지 않는다. 대기 상태와 최종 상태는 `runs/kuairand_pure/session_B_batch/status.json`에 기록한다. 대기는 학습 시작이 아니다.

전 단계 성공 후 작은 결과·manifest·상태·텍스트 로그를 지정된 세 결과 디렉터리에서만 커밋·푸시한다. 푸시 실패는 학습 실패와 구분해 publication=needs_attention으로 기록한다.
