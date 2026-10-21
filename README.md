# recsys-bench

데이터 정제와 데이터 증강을 **동일한 편집 예산**에서 비교하고, 정확도와 인기도 편향 두 축으로 측정하는 벤치마크 코드입니다.

연구 질문은 "학습 데이터를 편집해서 얻은 정확도 향상이 진짜 개선인가, 아니면 인기 아이템에 더 기댄 결과인가"입니다. 이걸 답하려면 모델, 분할, 측정 도구가 전부 고정된 채로 데이터 편집만 달라져야 합니다. 이 레포는 그걸 규칙이 아니라 코드로 강제합니다.

**본인 방법을 추가하시려면 [CONTRIBUTING.md](CONTRIBUTING.md)를 보세요.** 템플릿 하나 복사해서 세 군데만 고치면 나머지는 자동으로 연결됩니다.

## 파이프라인

```
원본 평점 파일
    |
    |  prepare_data.py          데이터셋당 딱 한 번
    v
data/ml1m/
    train.csv  valid.csv  test.csv  item_stats.csv  meta.json
    |
    |  intervene.py             또는 팀원의 정제·증강 스크립트
    v
runs/<조건>/
    train_edited.csv  manifest.json
    |
    |  run_backbone.py          RecBole이 학습만, 채점은 안 함
    v
runs/<조건>/
    topk.csv
    |
    |  evaluate.py              지표를 계산하는 유일한 곳
    v
results/results.csv            조건당 한 줄
```

### 고정되는 것과 달라지는 것

| | 모든 조건에서 고정 | 달라지는 것 |
|---|---|---|
| 데이터 | `valid.csv`, `test.csv`, `item_stats.csv`, 전체 아이템 목록 | `train_edited.csv` |
| 자 | 인기도, head/tail 경계, Coverage 분모 | 없음 |
| 모델 | 구조, 하이퍼파라미터, 시드, 에포크 상한과 early stopping 규칙 | 백본 (보고 축) |
| 지표 | `src/metrics.py` | cut-off K (보고 축) |

**인기도는 개입 전 학습 데이터에서 세고, 그 뒤로는 `item_stats.csv`를 읽기만 합니다.** 이게 이 레포에서 가장 중요한 불변 조건입니다. 자가 개입과 함께 움직이면, tail 상호작용을 지우는 정제 방법이 tail의 정의를 바꿔버려서 아무것도 안 좋아졌는데 편향이 줄었다는 결과가 나옵니다.

에포크는 **규칙만** 고정이고 **횟수**는 아닙니다. 검증 NDCG@20 기준 early stopping으로 멈추므로 조건마다 수렴 지점이 다릅니다. 에포크를 고정하면 늦게 수렴하는 조건이 불리해져서 개입 효과와 학습 부족이 섞입니다.

모델 설정은 `config/<백본>.yaml`이 최종 권한을 갖습니다. yaml이 정의한 값은 기본값에 덮이지 않고, 명령줄로 명시해야만 바뀝니다. RecBole은 `config_dict`가 yaml보다 우선이라 기본값을 무조건 넣으면 yaml 수정이 무시되고, 논문에 적은 것과 다른 설정으로 학습될 수 있습니다.

## 빠른 시작

### Colab

`notebooks/pipeline.ipynb`를 열고 셀 순서대로 실행하면 됩니다. 셀마다 한국어 설명이 붙어 있고 MovieLens-1M을 끝까지 돌린 실제 출력이 남아 있어서, 정상이면 어떤 숫자가 나오는지 대조할 수 있습니다.

### 연구실 서버

```bash
python -m venv .venv && source .venv/bin/activate

# torch 먼저. 이 기계의 CUDA 버전에 맞는 명령은
# https://pytorch.org/get-started/locally/ 에서 확인하세요. 아래는 CUDA 12.1용입니다.
pip install torch --index-url https://download.pytorch.org/whl/cu121

# --no-deps 필수. 이유는 아래 "설치 주의사항" 참고
pip install -r requirements.txt --no-deps
pip install -r requirements-runtime.txt

# 숫자를 믿기 전에 코드부터 검증
python -m pytest tests -q
python tests/smoke_pipeline.py
```

데이터 받기:

```bash
mkdir -p data/raw
wget -O data/raw/ml-1m.zip https://files.grouplens.org/datasets/movielens/ml-1m.zip
cd data/raw && unzip ml-1m.zip && cd ../..
```

조건 하나를 끝까지:

```bash
python src/prepare_data.py --raw data/raw/ml-1m/ratings.dat --out data/ml1m

# 학습 전에 준비된 데이터가 기준값과 맞는지 확인 (GPU 불필요, 몇 초)
python check_reference.py --data data/ml1m --data_only

python src/intervene.py --data data/ml1m --method baseline \
    --out runs/baseline_seed1 --seed 1

python src/run_backbone.py --data data/ml1m --run runs/baseline_seed1 \
    --backbone BPR --config config/bpr.yaml --seed 1 --topk 50

python src/evaluate.py --data data/ml1m --run runs/baseline_seed1 \
    --results results/results.csv
```

두어 개 이상 돌릴 때는 [그리드 실행](#그리드-실행)을 쓰세요.

## 출력 규약

업무 분담의 핵심입니다. 정제·증강 파이프라인은 RecBole도 지표도 몰라도 됩니다. `data/<데이터셋>/train.csv`를 읽고 자기 run 폴더에 두 파일만 내보내면 됩니다. `src/interventions/contract.py`가 둘 다 써주고, `_template.py`가 실행되는 예제입니다.

**`train_edited.csv`** 정확히 이 네 컬럼

```
user_id,item_id,rating,timestamp
```

**`manifest.json`** MovieLens-1M에서 정제 방법을 돌린 예

```json
{
  "method": "llard",
  "direction": "remove",
  "budget_requested": 39986,
  "n_edits_actual": 39873,
  "n_train_before": 799721,
  "n_train_after": 759848,
  "seed": 1,
  "data_dir": "/abs/path/to/data/ml1m"
}
```

`direction`은 `add`, `remove`, `both`, `none` 중 하나입니다. 제거와 추가를 같이 하는 하이브리드는 `both`이고, 이 경우 편집 수는 상호작용 집합의 대칭차로 셉니다. 추가 키를 넣으면 결과 표까지 따라오므로 방법별 하이퍼파라미터를 기록해두면 나중에 분석할 때 유용합니다.

틀리기 쉬운 세 가지:

1. **`valid.csv`와 `test.csv`는 절대 건드리지 않습니다.** 스모크 테스트가 바이트 단위로 검사합니다.
2. **요청한 예산이 아니라 실제 편집 수를 보고합니다.** 39,986개를 요청해 39,873개를 적용한 방법은 정확히 39,986개를 적용한 방법과 같은 예산이 아닙니다. `contract.py`가 대신 세줍니다.
3. **인기도를 다시 계산하지 않습니다.** 필요하면 `contract.popularity()`로 `item_stats.csv`를 읽으세요.

`write_outputs`가 방향이 뒤집힌 구현도 잡아냅니다. `remove`인데 데이터가 늘었거나 `none`인데 내용이 바뀌면 거부합니다.

## 실험 조건

`intervene.py`에 baseline과 통제군이 있고, 명명된 방법들은 팀원 각자의 파일입니다.

| 조건 | 방향 | 답하려는 질문 |
|---|---|---|
| `baseline` | none | 데이터를 그대로 뒀을 때 모델은 어떻게 하는가 |
| `random_drop` | remove | 정제의 선택 규칙이 중요한가, 양을 줄이는 것만으로 되는가 |
| `random_add` | add | 증강의 선택 규칙이 중요한가, 양을 늘리는 것만으로 되는가 |
| `repeat_add` | add | 새 쌍 없이 가중치만 더해도 효과가 있는가 |
| 정제 방법들 | remove | `baseline`이 아니라 `random_drop`과 비교 |
| 증강 방법들 | add | `random_add`, `repeat_add`와 비교 |

**통제군이 핵심입니다.** `baseline`보다 나은 정제 방법은 "이 데이터에서는 데이터가 적은 편이 낫다"를 보인 것뿐입니다. 같은 예산의 `random_drop`보다 나아야 그 선택 규칙이 정보를 담고 있다고 말할 수 있습니다.

## 지표

전부 `src/metrics.py`에 있고 손으로 계산한 값과 대조하는 테스트가 있습니다.

**정확도**

- `recall@K` test 아이템이 하나 이상인 유저에 대해 평균
- `ndcg@K` 이진 적합도, IDCG는 `min(K, |정답|)`에서 자름

**인기도 편향**

- `arp@K` 추천된 아이템의 개입 전 상호작용 수 평균. 원시 횟수라 데이터셋 간 비교는 불가
- `gini@K` 각 아이템이 몇 번 추천됐는지의 불평등도. **한 번도 추천 안 된 아이템을 0으로 포함**합니다. 빼면 열 개만 돌려막는 추천기가 평등해 보입니다
- `coverage@K` 추천된 서로 다른 아이템 수 / 전체 아이템 수
- `aplt@K` 추천 목록에서 tail이 차지하는 비율
- `tail_recall@K` 유저의 tail 정답에 한정한 recall. `tail_recall_support@K`에 해당 유저 수가 같이 나오므로 함께 보고해야 합니다

단일 지표로는 불충분합니다. 모든 유저에게 같은 비인기 아이템만 주는 추천기는 개인화가 전혀 없는데도 ARP가 훌륭하게 나오고, 그건 Coverage와 Gini가 잡습니다.

### head / tail 경계

`prepare_data.py --partition`으로 선택합니다.

- `two` head는 인기도 상위 20퍼센트, tail은 나머지 80퍼센트 (기본값, proposal과 일치)
- `three` head 20퍼센트, mid 60퍼센트, tail 하위 20퍼센트

`tail_recall`과 `aplt`가 여기서 정의된 tail을 쓰므로 두 모드의 수치는 비교할 수 없습니다. 선택은 `meta.json`에 기록됩니다. 아이템 개수 기준 분할이며, 누적 상호작용 비중으로 나누는 문헌도 있고 둘은 head 크기가 다릅니다.

## 데이터셋

`prepare_data.py`가 세 가지 형식을 데이터셋별 분기 없이 읽습니다. MovieLens `.dat`, camelCase 헤더가 있는 MovieLens `.csv`, 헤더 없는 Amazon ratings-only 파일입니다.

```bash
python src/prepare_data.py --raw data/raw/ratings_Beauty.csv --out data/beauty
```

컬럼 순서나 헤더가 다르면 `--columns user_id,item_id,rating,timestamp`로 지정하면 됩니다.

ID는 전 구간에서 문자열로 읽습니다. Amazon ASIN `0205616461`을 숫자로 읽으면 앞자리 0이 날아가 다른 상품과 합쳐지기 때문입니다.

**데이터셋당 한 번만 실행하고 결과를 보관하세요.** 다시 만들면 분할과 인기도 기준이 바뀌어 이전 결과와 비교할 수 없게 됩니다.

## 그리드 실행

서버에서, 또는 두어 개 이상 돌릴 때:

```bash
python run_grid.py --data data/ml1m \
    --methods baseline random_drop repeat_add random_add \
    --backbones BPR LightGCN --seeds 1 2 3 \
    --budget_frac 0.05 --device cuda --quiet
```

- **중단돼도 이어서 돌아갑니다.** `topk.csv`가 있는 run은 건너뛰므로 같은 명령을 다시 치면 됩니다
- **한 run이 실패해도 멈추지 않고** 끝까지 간 뒤 실패 목록을 보여줍니다
- `--dry_run`으로 계획만 확인할 수 있습니다
- 방법 이름은 시작 전에 전부 확인하므로 오타로 중간에 죽지 않습니다
- 예산 없이 편집 방법을 돌리면 거부합니다. 그대로 두면 아무것도 편집하지 않고 baseline을 그 방법 이름으로 재현해버립니다

위 명령은 통제군 네 개라 `4 × 2 × 3 = 24 run`입니다. 팀원 방법 네 개가 들어오면 계획된 그리드는 `8 × 2 × 3 = 48 run`입니다.

Colab T4 + MovieLens-1M 실측으로 BPR은 약 10분, LightGCN은 약 43분이므로 전체는 대략 21 GPU시간입니다. 중급 GPU 한 대로 이틀, 또는 Colab 여러 세션이면 되므로 분산 설정은 필요 없습니다.

`evaluate.py`는 여러 run 폴더를 한 번에 받고 `run_dir`로 중복을 거릅니다. 고치고 다시 채점하면 줄이 추가되지 않고 교체됩니다.

## 지금까지의 결과

MovieLens-1M, 시드 1, 편집 예산 5퍼센트(39,986개), K = 20. `reference/ml1m_seed1.json`에 기록돼 있습니다.

| 백본 | 조건 | Recall | NDCG | ARP | Gini | Coverage | Tail-Recall |
|---|---|---|---|---|---|---|---|
| BPR | baseline | 0.1050 | 0.0903 | 1112.61 | 0.8432 | 0.6396 | 0.0224 |
| BPR | random_drop | 0.1006 | 0.0804 | 1095.93 | 0.8357 | 0.6613 | 0.0253 |
| BPR | repeat_add | 0.1062 | 0.0913 | 1127.18 | 0.8499 | 0.6320 | 0.0214 |
| BPR | random_add | 0.0999 | 0.0897 | 1129.52 | 0.8533 | 0.6136 | 0.0188 |
| LightGCN | baseline | 0.1082 | 0.0923 | 1057.41 | 0.8334 | 0.6423 | 0.0278 |
| LightGCN | random_drop | 0.1009 | 0.0802 | 1093.09 | 0.8450 | 0.6083 | 0.0257 |
| LightGCN | repeat_add | 0.1082 | 0.0933 | 1076.19 | 0.8417 | 0.6232 | 0.0261 |
| LightGCN | random_add | 0.0999 | 0.0898 | 1200.99 | 0.8848 | 0.4830 | 0.0136 |

통제군만으로 관찰된 것 네 가지입니다. 시드 하나짜리라 유의한 차이가 아니라 관찰된 패턴으로 보고합니다.

- **개입 전에 이미 편향이 선명합니다.** 전체 아이템 평균 인기도는 234인데 추천된 아이템 평균은 1,113입니다. Tail-Recall은 전체 Recall의 약 5분의 1입니다
- **복제는 인기 쏠림의 증폭이고, 모델에 의존하지 않습니다.** `repeat_add`는 두 백본 모두에서 NDCG를 1.1퍼센트 올리면서 편향 지표 네 개를 전부 악화시켰습니다. 정확도만 봤다면 개선으로 기록됐을 조건입니다
- **무작위 삭제는 백본에 따라 부호가 뒤집힙니다.** BPR에서는 편향 지표가 전부 좋아지고 LightGCN에서는 전부 나빠집니다. 삭제는 그래프의 엣지를 끊고, tail이 그 전파 경로에 가장 많이 의존하기 때문입니다. 정제에 대한 결론이 백본에 달려 있다는 뜻이고, 백본을 둘 이상 쓰는 설계의 실증적 근거입니다
- **대충 하는 개입은 원하는 칸에 못 들어갑니다.** 여덟 조건 중 정확도가 오르면서 편향도 완화되는 것은 없습니다. 그 칸이 제대로 설계된 방법이 도달해야 할 곳입니다

## 재현성

`reference/ml1m_seed1.json`에 기준 실행이 기록돼 있고 `check_reference.py`가 새 환경을 대조합니다. 참여하는 모든 기계가 자기 숫자를 결과 표에 넣기 전에 통과해야 합니다. 둘 다 잘 도는 것처럼 보이는 환경이 서로 다른 값을 낼 수 있고, 평균에 섞인 뒤에 찾는 것보다 지금 찾는 쪽이 훨씬 쌉니다.

데이터 단계를 먼저 보세요. GPU 없이 몇 초면 끝나므로 전처리가 어긋났으면 한 시간짜리 학습 전에 잡힙니다.

```bash
python check_reference.py --data data/ml1m --data_only
```

몇 개 돌린 뒤에는 지표까지:

```bash
python check_reference.py --data data/ml1m --results results/results.csv
```

기준에 없는 run은 무시하므로 그리드가 반만 끝난 상태에서도 쓸 수 있습니다. 실패하면 차이와 함께 확인할 순서를 출력합니다.

기준값은 Colab T4에서 기록했습니다. 같은 환경이면 소수점 넷째 자리까지 맞고, GPU나 라이브러리 빌드가 다르면 끝자리가 흔들릴 수 있어 2퍼센트까지 허용하되 실제 차이를 항상 출력합니다.

같은 환경 안에서의 결정성은 더 강합니다. RecBole을 `reproducibility: True`로 설정했고, 같은 시드로 베이스라인을 다시 돌려 18개 지표가 출력된 모든 자리까지 동일하게 재현됐습니다. 따라서 본인 실행 두 개가 다르면 그건 잡음이 아니라 실제 차이입니다.

## 설치 주의사항

**`--no-deps`가 필요한 이유.** RecBole 1.2.1이 `ray<=2.6.3`을 요구하는데 그 버전은 최신 Python용 wheel이 없어서 `pip install recbole==1.2.1`이 `No matching distribution found for ray`로 실패합니다. RecBole이 ray를 쓰는 곳은 하이퍼파라미터 튜너뿐이고 이 프로젝트는 호출하지 않으므로 핀을 우회하고 실제 런타임 의존성을 `requirements-runtime.txt`에 따로 적었습니다. 설치 후 colorama, colorlog, ray에 대한 `dependency conflicts` 경고가 뜨는데 의도된 결과입니다.

**numpy나 scipy를 내리지 마세요.** RecBole 1.2.1이 NumPy 2와 SciPy 1.13보다 먼저 나온 건 맞지만, 최신 Colab 이미지에서 버전을 내리면 세션이 깨집니다. 미리 설치된 jax가 NumPy 2에만 있는 `numpy.dtypes.StringDType`을 요구하고, RecBole은 `torch.utils.tensorboard`를 거쳐 jax에 닿습니다. torch와 scipy도 NumPy 2 기준으로 빌드돼 있어서 `numpy.dtype size changed ... Expected 96 from C header, got 88` 또는 `module 'numpy.dtypes' has no attribute 'StringDType'`이 납니다.

대신 `src/_compat.py`가 반대쪽에서 간극을 메웁니다. `run_backbone.py`가 RecBole보다 먼저 불러오고 무엇을 패치했는지 출력합니다. 두 가지를 되살립니다.

- **NumPy 2.0에서 제거된 별칭들.** RecBole의 `Config.compatibility_settings()`가 `np.float = np.float_` 같은 대입을 해서, 없으면 config조차 만들지 못합니다
- **SciPy 1.13에서 제거된 `scipy.sparse.dok_matrix._update`.** LightGCN이 유저-아이템 인접행렬을 채울 때 호출하므로, 패치 없이도 BPR은 돌아가고 LightGCN만 `'dok_matrix' object has no attribute '_update'`로 실패합니다. `tests/test_compat.py`가 RecBole의 `get_norm_adj_mat`을 재현해 정규화된 라플라시안을 직접 계산한 D^(-1/2) A D^(-1/2)와 대조하므로, 에러가 안 나는 것만이 아니라 값까지 검증됩니다

## 알려진 한계

**중복 쌍.** `repeat_add`는 같은 `(user, item)` 쌍을 일부러 여러 번 씁니다. RecBole은 중복 행을 별개의 학습 샘플로 다루므로 새 엣지가 생기는 게 아니라 기존 상호작용의 가중치가 올라갑니다. 통제군의 의도가 그것이므로 논문에도 "데이터를 추가했다"가 아니라 그렇게 서술해야 합니다. `n_duplicate_pairs_in_train`이 run마다 기록됩니다.

**편집된 학습 데이터에서 사라진 유저.** 공격적인 정제는 어떤 유저의 상호작용을 전부 지울 수 있습니다. 그 유저는 `test.csv`에 남아 있으므로 모델이 학습되지 않은 임베딩으로 순위를 매깁니다. 현실적인 상황이라 조용히 손보지 않지만 수는 보고할 만합니다. baseline과 `n_users_ranked`를 비교하세요.

**백본은 BPR과 LightGCN만 지원합니다.** 둘 다 끝까지 검증했고 `config/`에 설정이 고정돼 있습니다. 다른 general recommender를 추가하려면 yaml을 같이 만들고 베이스라인을 기록해야 합니다. SASRec 같은 시퀀셜 모델은 명령줄에 이름을 추가하는 것으로는 안 됩니다. 데이터를 독립된 쌍이 아니라 유저별 시퀀스로 다뤄야 해서 atomic 파일, 분할 관례, top-K 목록의 의미가 전부 달라집니다.

**RecBole 버전.** 1.2.1을 기준으로 합니다. `benchmark_filename` 동작과 `full_sort_topk` 시그니처가 릴리스 간에 바뀔 가능성이 가장 높아서 `requirements.txt`에 고정했습니다.

## 레포 구조

```
run_grid.py            그리드 전체 실행, 재시작 가능, 서버용
check_reference.py     새 환경을 기록된 기준과 대조
CONTRIBUTING.md        브랜치 규칙과 방법 추가하는 법
requirements.txt       RecBole, --no-deps로 설치
requirements-runtime.txt   RecBole이 실제로 import하는 것들
reference/
    ml1m_seed1.json    기록된 데이터 통계와 지표
config/
    bpr.yaml           백본별 RecBole 설정, 조건 간 고정
    lightgcn.yaml
src/
    prepare_data.py    분할, 인기도, head/tail, 전체 아이템 목록
    intervene.py       baseline과 통제군
    run_backbone.py    RecBole 학습과 원본 ID로 top-K 내보내기
    evaluate.py        채점하고 결과 한 줄 추가
    metrics.py         모든 지표, 라이브러리 독립, 단위 테스트 있음
    _compat.py         RecBole 1.2.1용 NumPy 2 / SciPy 1.13 shim
    interventions/
        contract.py    공용 헬퍼와 출력 규약
        _template.py   복사해서 새 방법 시작
        <method>.py    팀원당 한 파일, 다른 사람은 건드리지 않음
tests/
    test_metrics.py    손으로 계산한 기댓값
    test_contract.py   단계 사이 연결부, 오타가 조용히 묻히는 곳
    test_compat.py     shim을 수치까지 검증
    test_loaders.py    원본 데이터 형식별 테스트
    smoke_pipeline.py  합성 데이터로 전 구간, GPU 불필요
notebooks/
    pipeline.ipynb     Colab 설명서, 셀별 해설과 실행 결과 포함
```

전부 평범한 파이썬입니다. 노트북은 이 스크립트들을 부르기만 하므로 GPU 서버에는 Jupyter가 필요 없고, `run_grid.py` 하나로 연구 전체가 돌아갑니다.
