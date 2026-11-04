# CoSeRec 증강 실험 결과 보고서 (`method/coserec`)

> 2026-11-02 · A100 80GB · seed 1 · 담당: Youngmin Im
> 원본 데이터: `results_a100/` · 프로젝트 공통 문서는 [아래](#recsys-bench)에 그대로 있습니다.

## 한 줄 요약

**CoSeRec 증강은 정확도를 해치지 않았고(6개 조건 모두 ±2.6% 이내), 6개 중 4개 조건에서 인기도 편향을 줄였습니다.** 특히 Amazon의 LightGCN과 SASRec은 Coverage가 각각 +18%, +39% 늘었습니다. 다만 **Amazon BPR에서는 반대로 편향이 커졌고**(ARP +15%), baseline과 측정 GPU가 달랐으며 같은 예산의 통제군(`random_add`)과는 아직 비교하지 않았습니다.

## 1. 방법

CoSeRec(Liu et al., 2021)은 아이템 상관관계를 기준으로 시퀀스를 증강하는 두 연산을 제안했습니다. 이 연구는 데이터를 편집한 효과만 따로 떼어 보려는 것이라, CoSeRec의 대조학습 목적함수는 쓰지 않고 **학습 전에 데이터를 고치는 전처리 단계로 바꿔서** 구현했습니다(`src/interventions/coserec.py`).

| 연산 | 하는 일 | 편집 수 |
|---|---|---|
| **Insert** | 유저 이력의 아이템 옆에 상관 높은 아이템을 하나 추가 | 1 |
| **Substitute** | 유저 이력의 아이템 하나를 상관 높은 아이템으로 교체 | 2 (삭제 1 + 추가 1) |

- **상관관계**: 학습 데이터에서 같은 유저 이력에 함께 등장한 횟수를 기준으로 계산한 아이템 간 코사인 유사도. 아이템별 빈도로 정규화해서 인기 아이템이 모든 아이템의 이웃이 되지 않게 했습니다. 아이템마다 상위 20개를 후보로 씁니다.
- **유저 선택**: 이력 길이에 비례해서 고릅니다(`user_weighting: history_length`).
- **예산**: 학습 상호작용의 5%이고, 그중 절반은 Insert, 절반은 Substitute에 씁니다(`sub_frac 0.5`).
  - ML-1M: 편집 39,986건, 학습 상호작용 799,721건 → 819,715건
  - Amazon: 편집 31,253건, 학습 상호작용 625,062건 → 640,689건
- **규약 준수**: `train.csv`만 읽습니다. 이미 있는 쌍이나 valid/test 쌍은 만들지 않고, 유저의 마지막 상호작용은 지우지 않습니다. 같은 seed면 결과가 같습니다.

## 2. 실험 설정

| | ML-1M | Amazon Video Games |
|---|---|---|
| 유저 / 아이템 | 6,040 / 3,416 | 94,762 / 25,612 |
| 백본 | BPR, LightGCN, SASRec | BPR, LightGCN, SASRec |
| 검증 주기 / 조기 종료 | 매 epoch / 10번 연속 개선 없으면 | **5 epoch마다 / 4번 연속 개선 없으면** |
| 비교 대상 | 팀 baseline (Colab T4) | 팀 baseline (Colab T4) |

모델 하이퍼파라미터는 `config/*.yaml`을 그대로 썼고, 검증 주기와 조기 종료도 각 데이터셋 baseline의 manifest와 똑같이 맞췄습니다. Amazon은 검증 한 번에 수 분이 걸려서 baseline도 5 epoch마다 검증했습니다. 이 설정을 맞추려고 `--eval_step` 옵션을 추가했습니다.

## 3. 결과

모든 지표는 @20 기준입니다. ↓는 낮을수록, ↑는 높을수록 인기도 편향이 적다는 뜻입니다.

### 3.1 baseline 대비 상대 변화 (%)

| 데이터셋 | 백본 | Recall | NDCG | ARP ↓ | Gini ↓ | Coverage ↑ | APLT ↑ | Tail recall ↑ | 편향 |
|---|---|---|---|---|---|---|---|---|---|
| ML-1M | BPR | −1.1 | −1.4 | −1.5 | −0.9 | **+5.4** | **+7.1** | +2.5 | 🟢 소폭 완화 |
| ML-1M | LightGCN | +0.2 | −0.5 | −0.8 | −0.8 | **+4.2** | **+3.5** | −3.9 | 🟢 소폭 완화 |
| ML-1M | SASRec | +2.4 | +2.6 | +2.4 | +1.0 | −1.1 | −2.1 | +0.3 | ⚪ 노이즈 수준 |
| Amazon | BPR | +2.2 | +1.0 | **+15.4** | +3.1 | **−5.9** | **−15.9** | −5.9 | 🔴 **악화** |
| Amazon | LightGCN | −1.9 | −2.6 | **−6.4** | −1.5 | **+18.3** | **+17.3** | +6.2 | 🟢 완화 |
| Amazon | SASRec | +1.2 | +1.1 | −2.0 | **−5.2** | **+39.1** | **+23.8** | **+15.8** | 🟢 **크게 완화** |

### 3.2 절대값 (baseline → coserec)

**ML-1M**

| 백본 | best epoch | Recall | NDCG | ARP | Gini | Coverage | APLT | Tail recall |
|---|---|---|---|---|---|---|---|---|
| BPR | 30 → 35 | 0.1054 → 0.1042 | 0.0925 → 0.0912 | 1178 → 1160 | 0.866 → 0.858 | 0.579 → 0.610 | 0.104 → 0.112 | 0.0186 → 0.0190 |
| LightGCN | 111 → 128 | 0.1085 → 0.1087 | 0.0930 → 0.0925 | 1074 → 1065 | 0.840 → 0.834 | 0.621 → 0.647 | 0.135 → 0.140 | 0.0269 → 0.0258 |
| SASRec | 51 → 107 | 0.2708 → 0.2774 | 0.2363 → 0.2426 | 622 → 636 | 0.663 → 0.669 | 0.802 → 0.792 | 0.379 → 0.371 | 0.1664 → 0.1668 |

**Amazon Video Games**

| 백본 | best epoch | Recall | NDCG | ARP | Gini | Coverage | APLT | Tail recall |
|---|---|---|---|---|---|---|---|---|
| BPR | 119 → 74 | 0.0684 → 0.0699 | 0.0301 → 0.0304 | 312 → 360 | 0.881 → 0.909 | 0.845 → 0.795 | 0.110 → 0.093 | 0.0117 → 0.0110 |
| LightGCN | 104 → 119 | 0.0833 → 0.0817 | 0.0371 → 0.0361 | 340 → 318 | 0.933 → 0.919 | 0.535 → 0.633 | 0.059 → 0.069 | 0.0117 → 0.0124 |
| SASRec | 14 → 74 | 0.1414 → 0.1432 | 0.0668 → 0.0675 | 294 → 288 | 0.908 → 0.860 | 0.633 → 0.880 | 0.146 → 0.181 | 0.0375 → 0.0434 |

## 4. 해석

1. **정확도는 유지됩니다.** 6개 조건 모두 Recall과 NDCG 변화가 ±2.6% 이내라 GPU 차이로 생기는 노이즈(약 2%)와 구분되지 않습니다. 증강이 정확도를 깎지는 않았습니다.
2. **인기도 편향은 대체로 줄어듭니다.** 6개 중 4개 조건에서 Coverage와 APLT가 함께 올랐습니다. 데이터가 희소한 Amazon에서 효과가 훨씬 컸습니다(Coverage +18~39%). ML-1M은 +4~5%였습니다.
3. **Amazon SASRec이 가장 좋았습니다.** 비인기 아이템이 추천에 더 자주 나오는 데 그치지 않고, 실제로 맞힌 비율(Tail recall)도 +16% 올랐습니다. 노출만 늘어난 게 아니라는 뜻입니다.
4. **Amazon BPR은 예외입니다.** 정확도는 그대로인데 ARP +15%, APLT −16%로 인기 아이템 쪽으로 더 쏠렸습니다. 같은 증강 데이터로 학습한 LightGCN과 SASRec은 좋아졌으니 데이터만의 문제는 아닙니다. 조기 종료 시점이 baseline보다 훨씬 빨랐던 점(119 → 74 epoch)이 영향을 줬을 수 있습니다.
5. **ML-1M SASRec은 효과가 없습니다.** 정확도와 편향 모두 노이즈 범위 안에서 움직였습니다.

## 5. 한계와 주의사항

- **측정 GPU가 다릅니다.** baseline은 Colab T4, coserec은 A100에서 측정했습니다. 약 2% 이내의 차이는 의미를 두기 어렵습니다. 같은 서버에서 다시 재려면 `METHODS="baseline" bash coserec_a100.sh`를 실행하면 됩니다.
- **통제군과 비교하지 않았습니다.** 이 프로젝트의 규칙상 증강 방법은 같은 예산의 `random_add`, `repeat_add`보다 나아야 선택 규칙이 의미 있다고 말할 수 있습니다. 위 결과는 baseline과만 비교한 것입니다.
- **학습 길이가 다릅니다.** SASRec은 coserec 쪽이 훨씬 오래 학습했습니다(ML 51 → 107, Amazon 14 → 74 epoch). Amazon SASRec의 개선 중 일부는 증강 효과가 아니라 학습을 더 오래 한 효과일 수 있습니다.
- **seed는 1개뿐입니다.**

## 6. 다음 단계

1. 같은 A100에서 baseline, `random_add`, `repeat_add`를 다시 돌려 공정하게 비교하기
2. Amazon BPR에서 편향이 커진 원인 분석: 증강으로 추가된 아이템의 인기도 분포, 조기 종료 시점의 영향
3. 인기도로 깎은 유사도: 유사도를 인기도^α로 나눠, α 값에 따른 정확도와 편향의 균형 곡선 그리기
4. `sub_frac`(0 / 0.5 / 1)과 예산(1 / 5 / 10%) ablation, seed 3개

## 6.1 2차 실험 (2026-11-04~): Insert 단독 + seed 3개

제안서상 증강은 "같은 수만큼 추가"이므로 **본 조건은 Insert만(`coserec_insert`, `sub_frac 0`, direction `add`)** 으로 하고, 위 Insert+Substitute(`coserec`)는 변형 조건으로 둡니다.

- **timestamp 수정** (`--stamp adjacent`, 기본값): 원본 CoSeRec 코드처럼 Insert는 기준 아이템 바로 앞, Substitute는 지운 아이템의 시각을 물려받습니다. 순서를 보는 SASRec에만 영향이 있습니다.
- **Insert+Substitute(`coserec`)는 seed 1만 참고용으로 둡니다.** BPR/LightGCN은 위 A100 결과를 그대로 씁니다(timestamp를 쓰지 않으므로 영향 없음). SASRec은 A100 결과가 `--stamp random`(유저 기간 안 무작위)이라 폐기하고, 수정된 timestamp로 seed 1만 다시 돌립니다.
- GPU는 맞추지 않기로 했습니다 (팀 결정).
- 새로 돌릴 20 run: `coserec_insert` × BPR/LightGCN/SASRec × seed 1~3, `coserec` × SASRec × seed 1, 각각 ML-1M/Amazon.

```bash
bash server_setup.sh                                   # 새 서버 1회 (환경, 데이터)
PLAN_ONLY=1 N_MACHINES=4 bash server_run.sh            # 배분표 보기
MACHINE=1 N_MACHINES=4 bash server_run.sh              # 서버마다 번호만 다르게
```

## 7. 재현

```bash
git checkout method/coserec
bash coserec_a100.sh                                   # ML-1M, BPR/LightGCN/SASRec
bash coserec_amazon.sh                                 # Amazon (data/amazon_video_games 필요)
# Amazon 병렬 실행 (GPU 1장에서는 이득이 거의 없음, 스크립트 주석 참고)
setsid nohup bash amazon_parallel.sh > amazon_parallel.log 2>&1 &
```

- `python`이 없고 `python3`만 있는 서버면 스크립트가 알아서 `python3`를 씁니다.
- 학습이 오래 걸리니 `setsid nohup`으로 띄우세요. 이번에 터미널 세션이 끊기면서 학습 프로세스가 같이 죽은 적이 있습니다.
- Amazon은 백본 하나에 1~2시간입니다. 검증 한 번(9.5만 유저 × 2.5만 아이템 전체 랭킹)에 A100 단독으로 약 1~4분, 다른 학습과 같이 돌리면 최대 10분이 걸립니다.

### 결과 파일 (`results_a100/`)

| 경로 | 내용 |
|---|---|
| `comparison_vs_baseline.csv` | 위 표의 원본 (baseline값, coserec값, 상대 변화율) |
| `results_ml1m.csv`, `results_amazon_video_games.csv` | `evaluate.py` 채점 결과 (모든 K) |
| `baseline_colab_t4_results.csv` | 비교에 쓴 팀 baseline |
| `runs/<dataset>/<run>/manifest.json` | 증강·학습 설정과 best epoch |
| `runs/<dataset>/<run>/topk.csv.xz` | top-50 추천 목록. `pd.read_csv`로 바로 읽히고, 재학습 없이 재채점할 수 있음 |
| `logs/<dataset>/` | run별 학습 로그 |

**체크포인트와 top-200 목록**은 코드 기록과 섞이지 않게 별도 브랜치 [`artifacts/coserec-a100-ckpt`](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/tree/artifacts/coserec-a100-ckpt)에 있습니다(약 440MB, main에 merge하지 마세요). top-200의 1~50위는 위 top-50과 똑같은 것을 확인했습니다. 체크포인트에서 재학습 없이 원하는 K만큼 다시 뽑으려면 `run_backbone.py --export_only <ckpt> --topk_out <파일>`을 쓰면 됩니다. `train_edited.csv`는 `--seed 1`로 똑같이 다시 만들 수 있습니다.

---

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

준비 스크립트가 두 개입니다. 분할을 **우리가 만드는** 경우와 데이터셋이 **이미 분할해서 주는** 경우입니다.

| 상황 | 스크립트 |
| --- | --- |
| 원본 상호작용 파일 하나 (MovieLens, Amazon 2014/2018) | `src/prepare_data.py` |
| train / valid / test가 이미 나뉘어 배포됨 (Amazon Reviews 2023 벤치마크) | `src/prepare_presplit.py` |

둘 다 똑같은 다섯 개 파일(`train.csv`, `valid.csv`, `test.csv`, `item_stats.csv`, `meta.json`)을 만들므로 그 뒤 단계는 완전히 동일합니다.

**데이터셋당 한 번만 실행하고 결과를 보관하세요.** 다시 만들면 분할과 인기도 기준이 바뀌어 이전 결과와 비교할 수 없게 됩니다.

### 원본 파일 하나를 직접 분할

```bash
python src/prepare_data.py --raw data/raw/ml-1m/ratings.dat --out data/ml1m
```

`.dat`(`::` 구분), camelCase 헤더가 있는 `.csv`, 헤더 없는 `.csv`, `.csv.gz`를 데이터셋별 분기 없이 읽습니다. 컬럼 순서가 다르면 `--columns`로 지정합니다.

ID는 전 구간에서 문자열로 읽습니다. Amazon ASIN `0205616461`을 숫자로 읽으면 앞자리 0이 날아가 다른 상품과 합쳐지기 때문입니다.

### ⚠️ Amazon ratings-only 파일의 컬럼 순서는 세대마다 다릅니다

| 세대 | 순서 | 헤더 |
| --- | --- | --- |
| 2014 (SNAP `ratings_*.csv`) | **user, item**, rating, timestamp | 없음 |
| 2018 (`amazon_v2`) | **item, user**, rating, timestamp | 없음 |
| 2023 (`rating_only/*.csv.gz`) | user_id, `parent_asin`, rating, timestamp | 있음 |

2018 세대는 **뒤집혀 있고**, 우리 기본값(헤더 없으면 user, item, rating, timestamp)과 반대입니다. 두 컬럼 모두 불투명한 영숫자 문자열이라 **값만 보고는 바뀐 걸 알 수 없습니다.** 유저와 아이템이 뒤바뀐 채로 k-core도 돌고 학습도 되고 결과표도 평범하게 나옵니다. 유저 수와 아이템 수의 보편적인 관계도 없어서(ML-1M은 유저가 더 많고 Amazon Beauty는 아이템이 훨씬 적음) 자동 판별도 불가능합니다.

그래서 `load_raw`가 **판단한 내용과 실제 파싱된 첫 줄들을 출력합니다.** `user_id` 칸에 `A3SGXH7AUHU8GW`가 아니라 `0205616461`이 있으면 뒤집힌 것이고, 이렇게 고칩니다.

```bash
--columns item_id,user_id,rating,timestamp
```

### Amazon Reviews 2023, 5-core leave-last-out

이 벤치마크는 분할을 직접 배포합니다. 공개된 수치가 바로 그 파일들 위에서 측정된 것이므로 **다시 분할하면 안 됩니다.** `prepare_presplit.py`가 주어진 분할을 그대로 쓰고 인기도, head/tail, 아이템 전체 목록만 얹습니다.

```bash
CAT=Video_Games
BASE=https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/last_out_w_his
mkdir -p data/raw/amazon
for SPLIT in train valid test; do
    wget -q --show-progress -P data/raw/amazon $BASE/$CAT.$SPLIT.csv.gz
done

python src/prepare_presplit.py \
    --train data/raw/amazon/$CAT.train.csv.gz \
    --valid data/raw/amazon/$CAT.valid.csv.gz \
    --test  data/raw/amazon/$CAT.test.csv.gz \
    --out   data/amazon_${CAT,,}
```

분할 규칙은 유저별 시간순 N개 중 train이 앞 N-2개, valid이 N-1번째, test가 N번째입니다. 즉 **유저마다 test 아이템이 정확히 하나**입니다. 그래서 이 데이터셋에서는 Recall@K가 사실상 Hit Rate@K이고 NDCG의 IDCG가 1입니다. 지표 코드는 그대로 맞게 동작하지만, **ML-1M의 Recall(유저당 test 약 10개)과 절대값을 나란히 놓고 비교하면 안 됩니다.** 이 연구가 하는 비교는 전부 데이터셋 안에서의 조건 간 비교이므로 영향은 없습니다.

파일에 들어 있는 `history` 컬럼은 버리지만, 버리기 전에 한 번 씁니다. `sequences.py`가 train + valid로 재구성한 이력과 대조해서 어긋나면 멈춥니다 (`--no-check_history`로 끌 수 있음). 같은 것을 서로 독립적으로 두 번 만들어 맞춰보는 것이라, 합성 데이터가 아닌 실제 데이터 위에서 시퀀스 빌더를 검증하는 가장 강한 수단입니다.

#### 카테고리 크기 주의

**`All_Beauty`는 쓸 수 없습니다.** 이름과 달리 5-core 통과 유저가 253명, 아이템 356개, train 2.0K입니다. 편집 예산 5퍼센트면 100개이고, 아이템 356개 위의 Gini와 Coverage는 거의 전부 잡음입니다.

| 카테고리 | 유저 | 아이템 | train / valid / test |
| --- | --- | --- | --- |
| All_Beauty | 253 | 356 | 2.0K / 253 / 253 ← 너무 작음 |
| Industrial_and_Scientific | 51.0K | 25.8K | (전체 412.9K) |
| Musical_Instruments | 57.4K | 24.6K | (전체 511.8K) |
| **Video_Games** | **94.8K** | **25.6K** | **625.1K / 94.8K / 94.8K** |
| Software | 146.4K | 17.6K | (전체 1.3M) |
| Beauty_and_Personal_Care | 729.6K | 207.6K | 5.2M / 729.6K / 729.6K ← 너무 큼 |

전체 카탈로그 대상으로 순위를 매기는 설계라 아이템이 20만 개가 되면 Colab에서 top-K 추출이 현실적이지 않습니다. 유저 5만~15만, 아이템 1만~4만 범위가 적당합니다.

`prepare_presplit.py`가 작은 데이터셋이면 경고를 출력합니다.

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

## 시퀀셜 백본 (SASRec)

`--backbones`에 `SASRec`을 추가하면 그대로 돕니다. 데이터 쪽은 아무것도 바뀌지 않고, 같은 `train_edited.csv` / `valid.csv` / `test.csv`를 읽습니다. `src/sequences.py`가 그 세 파일을 **행 모양만** 바꿔 RecBole에 넘깁니다.

- BPR, LightGCN: 한 행이 독립된 `(유저, 아이템)` 쌍
- SASRec: 한 행이 `(유저, 순서대로의 과거 이력, 다음 아이템)`

### 왜 test만 유저당 한 줄인가

train과 valid는 보통처럼 타깃 위치마다 한 행으로 펼칩니다. 시퀀셜 모델이 학습하는 단위가 그것이기 때문입니다. **test는 펼치지 않고 유저당 정확히 한 행**이고, 입력 이력은 test 기간 이전 전부(train + valid)입니다.

펼치면 test 상호작용이 16개인 유저가 추천 목록을 16개 만듭니다. Coverage와 Gini는 목록 단위로 세므로 SASRec은 10만 개 목록, BPR은 6천 개 목록으로 계산되고, 두 숫자는 같은 뜻이 아니게 됩니다. 한 줄로 두면 SASRec이 다른 백본과 **똑같은 질문**에 답합니다. "test 기간 이전을 다 봤을 때 K개를 추천하라." `evaluate.py`는 세 백본을 분기 없이 같은 코드로 채점합니다.

`tests/test_sequences.py`가 이 조건들을 지킵니다. 유저당 한 줄, test 아이템이 입력 이력에 섞이지 않음, 각 split 경계 준수, `max_len` 절단, 유저 누락 없음. 어기면 학습 전에 `SystemExit`으로 멈춥니다. 40분 학습한 뒤 이상한 결과표로 알게 되는 것보다 1초가 낫습니다.

### 비용

MovieLens-1M 규모(상호작용 100만, 유저 6,040명, `max_len=50`)에서 측정한 변환 비용입니다.

| 단계 | 시간 | 결과 |
| --- | --- | --- |
| `build_sequences` | 약 4초 | train 79만 행, valid 10만 행, **test 6,040행** |
| `validate` | 약 7초 | 불변 조건 5개 |
| atomic 파일 쓰기 | 약 2초 | 약 160MB |
| 피크 메모리 | 약 1GB | Colab 무료 티어에서도 여유 |

test가 10만 행이 아니라 6,040행인 것이 위에서 설명한 설계 그대로입니다.

학습 시간은 GPU에서 직접 재세요. BPR(약 10분)이나 LightGCN(약 43분)보다 느릴 것으로 보지만 아직 T4에서 측정하지 않았으므로 숫자를 적지 않았습니다. **첫 run의 벽시계 시간을 보고 그리드 규모를 정하세요.** 느리면 `config/sasrec.yaml`의 `MAX_ITEM_LIST_LENGTH`를 줄이는 쪽이 가장 효과가 큽니다 (단, 줄이면 기록된 설정이 바뀌므로 모든 조건을 같은 값으로 다시 돌려야 합니다).

### 주의할 설정 두 개

- **`MAX_ITEM_LIST_LENGTH`는 `config/sasrec.yaml`에서만 바꾸세요.** atomic 파일 절단 길이와 positional embedding 크기가 둘 다 이 값을 쓰므로 어긋나면 조용히 패딩되거나 잘립니다. `run_backbone.py`가 yaml에서 한 번 읽어 양쪽에 같은 값을 넘깁니다 (`--max_len`으로 덮을 수는 있음)
- **`alias_of_item_id`는 생략할 수 없습니다.** RecBole은 서로 다른 토큰 컬럼에 각각 다른 내부 id 공간을 줍니다. 이력 컬럼을 파일에서 읽어오는 이 구조에서는 `item_id`의 "i5"와 `item_id_list`의 "i5"가 다른 id가 되고, 모델은 엉뚱한 아이템을 가리키는 이력으로 학습합니다. **에러는 나지 않습니다.** `run_backbone.py`가 이 설정을 넣어두었습니다

### 거부되는 조합

`prepare_data.py --split random`으로 만든 데이터에 SASRec을 돌리면 학습 전에 멈춥니다. 무작위 분할은 유저 타임라인의 아무 지점에서나 test 아이템을 뽑으므로, 입력 이력에 **예측 대상보다 나중에 일어난** 상호작용이 들어갈 수 있고 "다음에 뭐가 오는가"라는 질문 자체가 성립하지 않습니다. 그래도 모델은 학습되고 결과표 한 줄은 평범하게 나오므로 막아두었습니다. BPR과 LightGCN은 순서를 보지 않으니 영향 없습니다.

### 쓸 가치가 있는지 먼저 확인

```bash
python check_temporal_signal.py --data data/ml1m
```

동점 비율, 유저당 서로 다른 타임스탬프 수, 한 타임스탬프에 몰린 비율을 재고 한국어로 판정을 출력합니다. MovieLens 타임스탬프는 시청 시각이 아니라 평가 입력 시각이고 Amazon ratings-only는 하루 단위라, 순서 신호가 약하면 SASRec이 배우는 "다음 아이템"의 상당 부분이 파일 순서에서 온 인위적인 것입니다. 수치는 `data/<dataset>/temporal_signal.json`에 저장되므로 논문의 한계에 그대로 인용할 수 있습니다.

Colab T4 + MovieLens-1M 실측으로 BPR은 약 10분, LightGCN은 약 43분이므로 전체는 대략 21 GPU시간입니다. 중급 GPU 한 대로 이틀, 또는 Colab 여러 세션이면 되므로 분산 설정은 필요 없습니다.

`evaluate.py`는 여러 run 폴더를 한 번에 받고 `run_dir`로 중복을 거릅니다. 고치고 다시 채점하면 줄이 추가되지 않고 교체됩니다.

## MovieLens 재실행 (해야 함)

아래 표의 8개 수치는 두 가지 수정 전에 기록된 것이라 지금 코드로는 재현되지 않습니다.

1. **best checkpoint 복원.** `trainer.fit`은 검증 성능이 오를 때마다 체크포인트를 저장하지만 끝나고 다시 불러오지 않습니다. 당시에는 마지막 에포크 가중치로 top-K를 내보냈고, `stopping_step: 10`이므로 최선보다 최대 10에포크 뒤의 모델이었습니다. 합성 데이터 실측으로 두 모델의 추천 슬롯 67퍼센트가 달랐습니다
2. **`random_add`의 정답 누출.** 위 "알려진 한계" 참고. 이 조건의 수치는 특히 믿을 수 없습니다

`data/ml1m`은 **다시 만들지 마세요.** `prepare_data.py`의 변경은 출력에 영향이 없습니다(출력 메시지 추가, `.gz` 지원, `parent_asin` 별칭). 다시 돌리면 분할과 인기도 기준이 새로 만들어져 오히려 비교가 깨집니다. 확인만 하면 됩니다.

```bash
python check_reference.py --data data/ml1m --data_only     # 통과해야 함

python run_grid.py --data data/ml1m \
    --methods baseline random_drop repeat_add random_add \
    --backbones BPR LightGCN --seeds 1 \
    --budget_frac 0.05 --device cuda --force --quiet
```

`--force`가 필요합니다. `topk.csv`가 있으면 건너뛰기 때문입니다. T4 실측 기준 약 3시간 반입니다. 끝나면 `reference/ml1m_seed1.json`의 `runs`를 갱신하고 `metrics_note` 블록을 지우세요.

## 지금까지의 결과 (수정 전 기록)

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

**증강이 정답을 만들어낼 수 있었습니다 (수정됨).** `random_add`는 "관측되지 않은 쌍"을 학습 데이터만 기준으로 골랐기 때문에, 어떤 유저의 valid/test 아이템을 조작해 학습에 넣을 수 있었습니다. 시퀀셜 모델에는 정답이 입력 이력으로 들어가고, BPR·LightGCN에서는 RecBole이 학습 이력을 추천 후보에서 마스킹하므로 그 아이템이 추천 불가가 되어 유저가 정답을 맞힐 수 없게 됩니다. ML-1M 규모에서 조작 쌍 39,986개 중 약 195개(유저의 약 3퍼센트)가 해당됩니다. 이제 `contract.heldout_pairs`로 후보에서 제외하고, `write_outputs`가 어떤 방법이든 중앙에서 거부합니다. **기록된 `random_add` 수치는 이 수정 전 값입니다.**

**`repeat_add`는 시퀀셜 백본에서 뜻이 달라집니다.** 중복 행은 원래 타임스탬프를 그대로 쓰므로 이력 안에서 원본 바로 옆에 붙습니다. 그러면 `[..., i3] → i3`, 즉 **방금 본 아이템을 맞히라는** 학습 샘플이 생깁니다. SASRec에는 거의 공짜 정답이라 정확도가 좋아 보일 수 있는데, 그건 증강의 효과가 아니라 중복이 시퀀스에서 만들어내는 인공적인 효과입니다. BPR과 LightGCN은 순서를 보지 않으므로 이 문제가 없습니다. SASRec의 `repeat_add` 숫자를 인용할 때는 반드시 이 점을 같이 쓰세요.

**편집된 학습 데이터에서 사라진 유저.** 공격적인 정제는 어떤 유저의 상호작용을 전부 지울 수 있습니다. 그 유저는 `test.csv`에 남아 있으므로 모델이 학습되지 않은 임베딩으로 순위를 매깁니다. 현실적인 상황이라 조용히 손보지 않지만 수는 보고할 만합니다. baseline과 `n_users_ranked`를 비교하세요.

단, **SASRec에서는 이 상황이 run을 멈춥니다.** 시퀀셜 모델은 읽을 이력이 없는 유저에게 추천을 만들 수 없어서 `sequences.py`가 학습 전에 `SystemExit`으로 끝냅니다. 그대로 진행하면 BPR은 그 유저에게 추천을 주고 SASRec은 안 주므로 두 백본이 서로 다른 유저 집합으로 비교됩니다. 그게 조용히 넘어가는 것보다 멈추는 쪽이 낫다고 판단했습니다. 어떤 방법이 이 한계에 걸리면, 그 방법 쪽에서 유저를 최소 한 개 상호작용은 남기도록 제한하는 것이 맞습니다.

**백본은 BPR, LightGCN, SASRec만 지원합니다.** 셋 다 `config/`에 설정이 고정돼 있습니다. 다른 모델을 추가하려면 yaml을 같이 만들고 베이스라인을 기록해야 합니다. BPR과 LightGCN은 MovieLens-1M에서 끝까지 돌려 수치를 기록했고, SASRec은 경로와 불변 조건까지 검증했지만 전체 그리드 수치는 아직 기록하지 않았습니다.

**기록된 기준 지표는 한 번 무효화됐습니다.** `reference/ml1m_seed1.json`의 `runs` 지표는 `run_backbone.py`가 학습 후 best checkpoint를 복원하기 전 코드로 기록된 값입니다. 당시에는 마지막 에포크 가중치로 top-K를 내보냈고, early stopping(`stopping_step: 10`) 때문에 최선 에포크보다 최대 10에포크 뒤의 모델이었습니다. `check_reference.py`가 이 사실을 눈에 띄게 출력하므로 metrics 단계의 FAIL은 환경 문제가 아닐 수 있습니다. 데이터 단계(`--data_only`)는 영향이 없습니다. 그리드를 다시 돌린 뒤 그 블록을 지우고 `runs`를 갱신하세요. 이제 어느 에포크의 모델인지가 `best_epoch`로 run마다 기록됩니다.

**MovieLens 타임스탬프는 평가 입력 시각입니다.** 시청 시각이 아니고, Amazon ratings-only 파일은 하루 단위라 같은 날 본 것이 전부 동점입니다. 시퀀셜 백본은 순서를 신호로 보므로, SASRec을 쓰기 전에 `check_temporal_signal.py`로 순서가 실제로 있는지 확인하고 그 수치를 논문의 한계에 적으세요.

**RecBole 버전.** 1.2.1을 기준으로 합니다. `benchmark_filename` 동작과 `full_sort_topk` 시그니처가 릴리스 간에 바뀔 가능성이 가장 높아서 `requirements.txt`에 고정했습니다.

## 레포 구조

```
run_grid.py            그리드 전체 실행, 재시작 가능, 서버용
check_reference.py     새 환경을 기록된 기준과 대조
check_temporal_signal.py   타임스탬프에 실제 순서가 있는지 진단 (SASRec 판단용)
CONTRIBUTING.md        브랜치 규칙과 방법 추가하는 법
requirements.txt       RecBole, --no-deps로 설치
requirements-runtime.txt   RecBole이 실제로 import하는 것들
reference/
    ml1m_seed1.json    기록된 데이터 통계와 지표
config/
    bpr.yaml           백본별 RecBole 설정, 조건 간 고정
    lightgcn.yaml
    sasrec.yaml
src/
    prepare_data.py    원본 파일 하나를 직접 분할, 인기도, head/tail, 아이템 목록
    prepare_presplit.py  이미 분할된 벤치마크를 그대로 수용 (Amazon 2023)
    intervene.py       baseline과 통제군
    run_backbone.py    RecBole 학습과 원본 ID로 top-K 내보내기
    sequences.py       고정 분할을 시퀀셜 백본용 시퀀스 표로 변환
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
    test_sequences.py  시퀀스 변환의 누출 금지와 비교 가능성
    test_presplit.py   사전 분할 수용, history 교차 검증
    smoke_pipeline.py  합성 데이터로 전 구간, GPU 불필요
notebooks/
    verify_colab.ipynb Colab에서 코드가 도는지 30분 안에 확인 (본 실행 전)
    pipeline.ipynb     Colab 설명서, 셀별 해설과 실행 결과 포함
```

전부 평범한 파이썬입니다. 노트북은 이 스크립트들을 부르기만 하므로 GPU 서버에는 Jupyter가 필요 없고, `run_grid.py` 하나로 연구 전체가 돌아갑니다.
