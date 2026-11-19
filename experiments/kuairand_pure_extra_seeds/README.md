# KuaiRand-Pure 추가 seed (세션 E) · protocol-lock 밖의 확장

`pure-v1`은 seed 1 하나로 잠겨 있다(`plan.json`, lock이 `plan.json`·`config.json`·코드 해시를 고정). 세션 E는 같은 담당(uniform_prune × BPR·LightGCN)을 seed 2, 3으로 더 돌린다. **이 결과는 L이 검증한 18개 pure-v1 표에 합치지 않는다.** 합치려면 seed를 포함한 프로토콜 확장과 L 재검증이 필요하다.

## 왜 별도 디렉터리인가

`run_experiments.py`는 job마다 `protocol_lock.verify`를 호출하고, 이는 `experiments/kuairand_pure/`의 `*.py`·config·plan 해시를 비교한다. 그 디렉터리의 파일을 고치거나 `.py`를 추가하면 모든 세션의 큐가 `lock mismatch`로 멈춘다. 그래서 잠긴 코드는 그대로 두고 여기에 사본을 만든다.

- `make_fork.py`: 잠긴 5개 파일(`common/apply_methods/models/train/evaluation`)을 복사하고, 정해진 문자열 치환 몇 개만 적용해 `impl/`을 만든다(각 치환은 정확히 한 번 일치해야 함). 변경은 [code-diff.patch](code-diff.patch)에 전부 있다.
- 바뀐 것은 seed뿐이다. 편집 표본 seed, 모델·샘플링 seed, manifest의 seed 필드, 출력 경로(`runs/kuairand_pure/extra_seeds/s<seed>/`). 데이터·ID mapping·평가 입력은 잠긴 `runs/kuairand_pure/pure-v1/data`를 읽기 전용으로 공유하고, 학습·평가·GAUC 모델 선택·early stopping 코드는 그대로다.
- `run_seed.py`: 시작 전에 (1) lock이 `ready=true`인지, (2) 데이터 파일 해시 전부가 lock의 `inputs.data`와 같은지, (3) 편집 전 train이 lock의 baseline과 같은지, (4) 잠긴 큐가 돌고 있지 않은지를 검사한다. seed 1은 거부한다(잠긴 큐 담당).

## 사본 검증

seed 1로 사본의 `apply_methods`를 돌리면 lock의 해시와 정확히 같다: uniform_prune `bafb4e0c…`, random_drop `e8fdce98…`. seed 2, 3은 같은 예산 24,446건을 삭제하고 표본만 다르다(uniform_prune seed 2 `1320c32c…`, seed 3 `f95a9032…`).

## 해석 주의

seed 3개는 uniform_prune 편집 표본과 모델 초기화·음성 샘플링을 함께 바꾼 것이다. 두 요인을 분리하지 못하며, seed 3개로 통계적 유의성을 주장하지 않는다. uniform_prune은 random_drop과 같은 균등 삭제 분포의 다른 구현이다.

## 다른 세션의 확장 도구와의 관계

C·G·H 등 다른 세션도 같은 이유로 seed 확장 도구를 올렸다(`experiments/kuairand_pure/extension_*/`, `seed_extension/make_seed_copy.py`). 도구마다 구현이 달라, 같은 seed라도 편집 표본·초기화가 다른 세션과 같다고 가정하지 않는다. 표로 합치기 전에 편집 train 해시와 seed가 모델 초기화·음성 샘플링에 쓰이는 방식이 일치하는지 대조해야 한다. 이 디렉터리는 E의 uniform_prune 전용으로만 쓴다.

## 결과 (session E, uniform_prune, 3 seed)

seed 1은 locked 큐(`../kuairand_pure/results/session_E/`)의 결과이고, seed 2·3만 이 폴더의 결과입니다. 최적 epoch는 valid GAUC 기준입니다.

| 백본 | seed | 최적 epoch | 학습 epoch 수 | 최적 valid GAUC |
|---|---:|---:|---:|---:|
| BPR | 1 | 95 | 120 | 0.5870 |
| BPR | 2 | 65 | 90 | 0.5842 |
| BPR | 3 | 70 | 95 | 0.5874 |
| LightGCN | 1 | 85 | 110 | 0.5817 |
| LightGCN | 2 | 200 | 225 | 0.5849 |
| LightGCN | 3 | 20 | 45 | 0.5781 |

LightGCN은 seed마다 최적 epoch가 크게 다릅니다. seed 2·3은 protocol-lock 밖의 결과이므로 pure-v1 18-run 표에 합치지 않습니다.
