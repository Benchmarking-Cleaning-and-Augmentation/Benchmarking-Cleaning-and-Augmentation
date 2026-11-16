# 추가 seed 실행 · A 담당

사용자 지시: KuaiRand를 총 3 seed로 만든 뒤, 기존 실험에 seed 2개를 추가한다. 기존 배정 A를 유지해 baseline × BPR/LightGCN만 담당하며 SASRec이나 다른 세션의 기법은 실행하지 않는다.

- 기존 seed 1 결과는 재사용한다. 추가 seed는 2, 3이다.
- 순서: KuaiRand-Pure BPR/LightGCN seed 2·3 총 4회 → Baby Products BPR/LightGCN seed 2·3 총 4회.
- “기존 실험”은 현재 A 배정인 Baby Products baseline으로 해석한다. 더 넓은 범위라는 답이 오면 후속 큐만 수정하고 이미 완료한 결과는 보존한다.
- Pure의 L 검증 완료 lock, 원본·분할·ID mapping·baseline train·모델과 학습/평가 함수를 재사용한다. 추가 seed는 초기화·셔플·음성 추출 난수만 바꾼다. baseline은 데이터 편집이 없어 입력 train이 3 seed 모두 같다.
- 원래 Pure 실행기와 ready lock은 바꾸지 않는다. `pure_engine.py`는 L 검증된 `train.execute`에서 seed 인자와 provenance만 추가한 export adapter다. numerical 모델·fit·Scorer·평가는 원본 함수를 그대로 import한다. 이 추가 adapter 자체를 L이 별도로 검증했다고 표시하지 않는다.
- `checks/test_seed_repeats.py`에서 seed 1 원본 실행기와 adapter의 모델 가중치/점수/지표 일치, 같은 seed 재현, 다른 seed 가중치 변화, 고정 평가 지원 수를 검증한다.
- Baby는 기존 고정 `method/coserec@9cf11dda` 코드와 기존 데이터, baseline train을 그대로 재사용해 `--seed 2`/`--seed 3`으로 실행한다. Pure의 GAUC 모델 선택과 Baby의 NDCG@20 선택을 섞지 않는다.
- 한 머신 한 순차 큐, CPU 4스레드, 기존 최대 300 epoch와 조기 종료·배치 설정 유지. 원본 결과와 새로운 결과 경로를 분리한다.

새 lock은 기존 Pure lock SHA, 기존 Baby 데이터·소스 SHA, 추가 adapter/큐 코드 SHA와 seed별 resolved config SHA를 함께 고정한다. 일반 Git에는 지표·해시·상태·로그만 올리며 원본 가중치/점수는 runtime에 보존한다. 집계는 각 모델·소스·metric별 n=3 평균과 표본 표준편차(ddof=1)를 제공하며 세 번으로 유의성을 주장하지 않는다.

## 현재 환경에서 실행

```bash
# 원래 seed 1 소스가 다른 위치라면 --baby-runtime만 그 경로로 바꾼다.
python -m pytest experiments/seed_repeats/checks -q
python experiments/seed_repeats/repeat_queue.py --baby-runtime /workspace/experiments/baby_products --dry-run
# 코드가 커밋된 다음 lock을 만들고, lock/근거를 커밋·푸시한다.
python experiments/seed_repeats/repeat_queue.py --baby-runtime /workspace/experiments/baby_products --create-lock
python experiments/seed_repeats/repeat_queue.py --baby-runtime /workspace/experiments/baby_products --publish
```

큐는 모델마다 별도 프로세스를 사용하고, 각 run 완료 후 가중치와 산출물 해시·평가 분모를 확인해 Git 결과와 집계표를 갱신·푸시한다. 실패 시 해당 위치에서 중단하고 로그와 실패 상태를 보존한다. 성공적으로 완료된 run은 해시 확인 후 건너뛰며, 미완료 파일이 있는 run은 임의로 덮어쓰지 않는다. 일반/무작위 노출 평가와 Baby full-sort 정확도는 별도 그룹으로 집계한다.

원격의 다른 세션도 A–L 배정을 유지해 seed를 확장 중인 것을 확인했다. 공통 수집 관례에 맞춰 완료한 작은 산출물은 `experiments/kuairand_pure/results/extension_A_seed2/`, `extension_A_seed3/`와 Baby의 같은 이름 디렉터리에도 저장한다. 원래 `results/session_A/` seed 1은 덮어쓰지 않는다. 이 디렉터리의 결과는 두 데이터셋을 잇는 큐 상태와 3-seed 집계를 보관한다.
