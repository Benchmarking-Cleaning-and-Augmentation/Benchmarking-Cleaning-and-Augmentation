# 팀 작업 가이드

각자 브랜치에서 자기 방법을 구현하고 합치는 방식입니다. 이 문서의 규칙만 지키면 머지 충돌이 구조적으로 생기지 않습니다.

## 담당

| 담당자 | 방법 | 파일 |
| --- | --- | --- |
| Youngmin Im | CoSeRec 기반 증강 | `src/interventions/coserec.py` |
| Bonwoo Koo | LLaRD 기반 정제 | `src/interventions/llard.py` |
| Esther Kang | LLMRec 기반 증강 | `src/interventions/llmrec.py` |
| Yeji Kim | 균일 무작위 가지치기 | `src/interventions/uniform_prune.py` |
| Yunji Son | 베이스라인, 지표, 파이프라인 | 그 외 전부 |

## 머지가 안 깨지는 이유

**각자 새 파일 하나만 추가하고, 공유 파일은 아무도 수정하지 않습니다.**

네 명이 모두 `src/intervene.py`를 고치면 합칠 때 전부 충돌합니다. 대신 각자 `src/interventions/` 아래에 자기 파일을 새로 만들면, 서로 겹치는 줄이 하나도 없어서 git이 자동으로 합칩니다.

그래서 아래 파일은 수정하지 말아 주세요. 수정이 필요하면 윤지에게 말씀해 주시면 됩니다.

```
src/prepare_data.py       src/run_backbone.py
src/evaluate.py           src/metrics.py
src/intervene.py          src/interventions/contract.py
src/_compat.py            run_grid.py
config/                   tests/
```

## 내 방법 추가하기

### 1. 브랜치를 만듭니다

```bash
git checkout -b method/coserec
```

### 2. 템플릿을 복사합니다

```bash
cp src/interventions/_template.py src/interventions/coserec.py
```

템플릿은 그대로도 실행됩니다. 먼저 한 번 돌려보시면 입출력 구조가 눈에 들어옵니다.

```bash
python src/interventions/_template.py \
    --data data/ml1m --out runs/tmpl --budget_frac 0.05 --seed 1
```

### 3. 세 군데만 고칩니다

- `apply()` 함수의 본문: 여기에 방법을 구현합니다
- `write_outputs`의 `method`: 방법 이름
- `write_outputs`의 `direction`: `add`, `remove`, `both`, `none` 중 하나
    - 제거와 추가를 함께 하는 하이브리드 방법은 `both`입니다. 이 경우 편집 수는 상호작용 집합의 대칭차로 세어집니다. 행 개수만으로는 무슨 일이 있었는지 알 수 없기 때문입니다

나머지는 건드릴 필요가 없습니다.

### 4. 돌려보고 커밋합니다

```bash
python src/interventions/coserec.py \
    --data data/ml1m --out runs/coserec_test --budget_frac 0.05 --seed 1
```

`runs/coserec_test/`에 `train_edited.csv`와 `manifest.json`이 생기고 `n_edits_actual`이 요청한 예산과 맞으면 성공입니다.

## 출력 규약

RecBole도 지표 코드도 몰라도 됩니다. `data/ml1m/train.csv`를 읽고 아래 두 파일만 내보내면 나머지는 기존 스크립트가 처리합니다.

**`train_edited.csv`** 정확히 이 네 컬럼

```
user_id,item_id,rating,timestamp
```

**`manifest.json`** `write_outputs`가 알아서 만들어 줍니다

```json
{
  "method": "coserec",
  "direction": "add",
  "budget_requested": 39986,
  "n_edits_actual": 39986,
  "n_train_before": 799721,
  "n_train_after": 839707,
  "seed": 1,
  "data_dir": "/abs/path/to/data/ml1m"
}
```

`write_outputs`의 `extra` 인자에 방법별 하이퍼파라미터를 넣으면 결과 표까지 그대로 따라옵니다. 나중에 "임계값별로 묶어서 보기" 같은 분석이 가능해집니다.

## 지켜야 할 다섯 가지

**1. `valid.csv`와 `test.csv`는 절대 건드리지 않습니다.**

모든 조건이 같은 정답지로 채점되어야 비교가 성립합니다. 스모크 테스트가 개입 전후로 두 파일이 바이트 단위로 같은지 검사합니다.

**2. 편집 예산을 지킵니다.**

`--budget` 또는 `--budget_frac`으로 들어옵니다. 정제와 증강을 같은 예산에서 비교하는 것이 이 연구의 핵심 설계라, 예산을 무시하면 비교가 무의미해집니다.

요청한 만큼 정확히 못 쓰는 경우(후보가 모자라는 등)에는 그대로 두시면 됩니다. `write_outputs`가 실제 편집 수를 세어 기록하고, 비교는 그 값으로 합니다.

**3. 인기도를 다시 계산하지 않습니다.**

인기도가 필요하면 `item_stats.csv`를 읽어 주세요. `contract.py`의 `popularity(stats)`와 `tail_items(stats)`가 바로 쓸 수 있는 형태로 돌려줍니다.

수정하려는 학습 파일에서 인기도를 다시 세면, 자와 측정 대상이 함께 움직여서 아무것도 안 좋아졌는데 편향이 줄었다는 결과가 나옵니다. 이 파이프라인에서 가장 중요한 불변 조건입니다.

**4. 시드가 같으면 결과가 같아야 합니다.**

무작위성이 필요하면 템플릿이 넘겨주는 `rng`만 쓰시고, `random` 모듈이나 `np.random`의 전역 상태는 쓰지 말아 주세요.

**5. 파일을 직접 쓰지 말고 `write_outputs`를 씁니다.**

컬럼 순서, manifest 키, 편집 수 계산이 전부 거기서 통일됩니다.

## LLM을 쓰는 방법의 경우

LLMRec, LLaRD처럼 LLM 호출이 들어가는 방법은 두 가지를 더 지켜 주세요.

**생성 결과를 캐시에 저장합니다.** 같은 입력에 같은 출력이 나와야 재현이 됩니다. 호출 결과를 `runs/<이름>/llm_cache.json` 같은 파일에 남기고, 캐시가 있으면 재사용하도록 해 주세요. API를 다시 부르는 비용도 줄어듭니다.

**어떤 모델을 썼는지 manifest에 남깁니다.** `extra={"llm_model": "gpt-4o-mini", "n_api_calls": 1234}` 처럼요. 모델이 바뀌면 결과가 바뀌므로 기록이 없으면 나중에 설명할 수 없습니다.

## 돌려보기

### 한 조건만

```bash
python src/interventions/coserec.py --data data/ml1m --out runs/t --budget_frac 0.05 --seed 1
python src/run_backbone.py --data data/ml1m --run runs/t --backbone BPR --config config/bpr.yaml --seed 1 --topk 50 --device cuda
python src/evaluate.py --data data/ml1m --run runs/t --results results/results.csv --ks 10 20 50
```

### 전체 그리드

서버에서는 이쪽이 편합니다. 중단되어도 이어서 돌릴 수 있습니다.

```bash
python run_grid.py --data data/ml1m \
    --methods baseline random_drop repeat_add random_add coserec llard llmrec uniform_prune \
    --backbones BPR LightGCN \
    --seeds 1 2 3 \
    --budget_frac 0.05 \
    --device cuda --quiet
```

`--dry_run`을 붙이면 무엇이 돌고 무엇이 건너뛰어지는지만 보여 주고 끝납니다. 처음에는 이걸로 확인하시는 편이 좋습니다.

이미 끝난 run은 자동으로 건너뛰므로, 중간에 세션이 끊기면 같은 명령을 다시 치면 됩니다. 실패한 run이 있어도 멈추지 않고 끝까지 돌린 뒤 마지막에 목록을 보여 줍니다.

## 환경이 맞는지 먼저 확인하기

서버든 Colab이든, 처음 환경을 세팅했으면 **자기 숫자를 믿기 전에** 이걸 돌려 주세요.

```bash
python check_reference.py --data data/ml1m --data_only
```

GPU 없이 몇 초면 끝납니다. 데이터 준비 단계가 어긋나 있으면 여기서 잡히므로, 40분짜리 학습을 돌린 뒤에 알게 되는 일을 막아 줍니다.

학습을 몇 개 돌린 뒤에는 지표까지 같이 봅니다.

```bash
python check_reference.py --data data/ml1m --results results/results.csv
```

기준값은 `reference/ml1m_seed1.json`에 들어 있습니다. Colab T4에서 기록한 값이고, 같은 환경이면 소수점 넷째 자리까지 맞습니다. GPU나 라이브러리 빌드가 다르면 끝자리가 흔들릴 수 있어서 2%까지는 통과시키고, 실제 차이는 항상 출력합니다.

참고로 기준이 되는 베이스라인 수치는 이렇습니다.

| 백본 | Recall@20 | NDCG@20 |
| --- | --- | --- |
| BPR | 0.1050 | 0.0903 |
| LightGCN | 0.1082 | 0.0923 |

여기서 크게 벗어나면 다음 순서로 확인하시면 됩니다.

1. 원본 파일. MovieLens 판본이 다르거나 다운로드가 중간에 끊기면 상호작용 수부터 달라집니다
2. `prepare_data.py`에 넘긴 인자. `meta.json`에 기록되어 있으니 기준 파일과 바로 비교할 수 있습니다
3. 라이브러리 버전. `python -m pytest tests -q`가 통과하는지 보면 코드 문제인지 환경 문제인지 갈립니다
4. 데이터는 맞는데 지표만 다르다면 백본 설정, 시드, GPU 종류

`check_reference.py`가 실패하면 이 순서를 그대로 출력해 주니 외우실 필요는 없습니다.

## 커밋 전 확인

```bash
python -m pytest tests -q
python tests/smoke_pipeline.py
```

둘 다 통과해야 합니다. 특히 스모크 테스트는 네 단계가 서로 맞물리는지를 보는 것이라, 자기 방법만 돌려본 것으로는 잡히지 않는 문제를 잡아 줍니다.

## 데이터셋

`data/ml1m`은 **한 번 만들면 다시 만들지 않습니다.** 다시 만들면 분할과 인기도 기준이 달라져서 이전 결과와 비교할 수 없게 됩니다.

Amazon 데이터셋은 이렇게 준비합니다.

```bash
python src/prepare_data.py \
    --raw data/raw/ratings_Beauty.csv \
    --out data/beauty \
    --k_core 5 --split temporal --partition two --seed 0
```

헤더가 없는 파일도 자동으로 처리되고, 컬럼 순서가 다르면 `--columns`로 지정할 수 있습니다.

```bash
--columns user_id,item_id,rating,timestamp
```

데이터셋마다 `data/` 아래 폴더가 따로 생기고, 그 뒤로는 `--data data/beauty`처럼 가리키기만 하면 나머지는 동일합니다.

## 파이프라인을 처음 보신다면

`notebooks/pipeline.ipynb`를 먼저 열어 보세요. 셀마다 무엇을 하는 셀인지, 무엇을 주의해야 하는지가 한국어로 적혀 있고, MovieLens-1M을 끝까지 돌린 실제 출력이 그대로 남아 있습니다. 자기 환경에서 나온 숫자가 맞는지 눈으로 대조하기에도 좋습니다.
