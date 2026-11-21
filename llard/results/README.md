# LLaRD head drop 결과 (Bonwoo)

3-seed 실험의 결과를 모아 둔 폴더입니다. 레포 루트의 `results/`는 `.gitignore`에 있어서 여기에 따로 올립니다.

- 방법 3개: `baseline`(데이터 그대로), `llard_head_drop`(LLaRD head drop), `head_random_drop`(head random drop)
- 예산: 학습 상호작용의 5%
- 데이터셋 4개: `ml1m`, `amazon_video_games`, `amazon_cds_and_vinyl`, `amazon_baby_products`
- 백본 3개: BPR, LightGCN, SASRec
- seed 1, 2, 3
- 모두 108 run이고 모두 끝났습니다. 팀 파이프라인(`run_grid.py`, `src/evaluate.py`)으로 학습하고 평가했습니다.

방법 설명은 [../README.md](../README.md)에, 논문과 다르게 한 점은 [../docs/deviations.md](../docs/deviations.md)에 있습니다.

## 파일

| 파일 | 내용 |
| --- | --- |
| `all_runs.csv` | run마다 한 줄 (108줄). 지표 @10, @20, @50 |
| `summary.csv` | 데이터셋, 백본, 방법마다 한 줄 (36줄). seed 평균, 표준편차, baseline 대비 변화율. @20만 |
| `head_drop_full.tex` | 데이터셋별 LaTeX 표. 평균과 표준편차, @20 |
| `head_drop_summary.tex` | baseline 대비 변화율(%) LaTeX 표. Recall과 Tail recall, @20 |
| `STATUS.md` | 조합별로 끝난 seed 수. 빠진 run은 없습니다 |
| `knowledge_summary.md` | LLM 지식 생성 통계 (처리량, 토큰 수, noise 비율) |
| `topk/<dataset>/<method>-<backbone>-s<seed>.csv.gz` | 유저별 추천 top-20 |

표와 `summary.csv`는 `llard/analysis/make_tex_tables.py`가 만들었습니다. `all_runs.csv`는 `llard/analysis/collect_results.py`의 출력에서 이 세 방법만 남기고 로컬 경로 열을 뺀 것입니다.

## `all_runs.csv` 열

| 열 | 뜻 |
| --- | --- |
| `dataset`, `method`, `backbone`, `seed` | run 조건 |
| `budget` | 예산 비율. baseline은 0.0, 두 정제 방법은 0.05 |
| `budget_requested` | 예산을 상호작용 개수로 바꾼 값 |
| `n_edits` | 실제로 지운 상호작용 수 |
| `n_train_before`, `n_train_after` | 정제 전후 학습 상호작용 수 |
| `n_users_ranked` | 추천 목록을 만든 유저 수 |
| `n_users_with_truth` | test 상호작용이 있는 유저 수 (정확도 지표의 분모) |
| `recall@K` | 유저의 test 아이템 중 top-K에 든 비율의 평균 |
| `ndcg@K` | 이진 relevance NDCG의 평균 |
| `arp@K` | 추천 아이템의 학습 상호작용 수(정제 전 기준) 평균. 낮을수록 덜 인기 편향 |
| `aplt@K` | top-K 중 tail 아이템 비율의 평균 |
| `tail_recall@K` | test 아이템 중 tail 아이템만으로 계산한 recall |
| `tail_recall_support@K` | test에 tail 아이템이 있어서 tail recall에 들어간 유저 수 |
| `gini@K` | 아이템별 추천 횟수의 Gini 계수. 낮을수록 고르게 추천 |
| `coverage@K` | 한 번이라도 추천된 아이템의 비율 |
| `epochs_configured` | 최대 epoch |
| `max_item_list_length` | SASRec 입력 시퀀스 길이. 다른 백본은 비어 있음 |
| `best_epoch`, `best_valid_score` | valid NDCG@20이 가장 높았던 epoch와 그 값 |

head와 tail은 팀 고정 분할의 학습 상호작용 수 상위 20% 아이템과 나머지입니다(`data/<ds>/item_stats.csv`).

## `summary.csv` 열

- `dataset`, `backbone`, `method`, `n_seeds`(3)
- `<지표>@20_mean`, `<지표>@20_std`: seed 3개의 평균과 표본 표준편차
- `<지표>@20_rel`: 같은 데이터셋과 백본의 baseline 평균 대비 변화율(%). `(방법 평균 / baseline 평균 - 1) * 100`. baseline 줄은 0입니다.
- 지표는 recall, ndcg, arp, gini, coverage, aplt, tail_recall입니다.

## 추천 목록 (`topk/`)

유저마다 한 줄입니다. `items`에는 top-20 아이템 id가 순위 순서대로 공백으로 이어져 있습니다. 첫 번째가 1위입니다.

```
user_id,items
1,2858 364 1196 ...
```

- id는 팀 데이터(`data/<ds>/train.csv`)의 `user_id`, `item_id` 문자열 그대로입니다.
- 데이터셋의 모든 유저(학습 데이터에 있는 유저 전원)가 들어 있습니다.
- 원래 run은 top-50을 저장했지만 보고 지표가 @20이라서 20개만 남겼습니다. top-50 원본(`runs/<ds>/<run>/topk.csv`)은 파일 하나가 최대 320 MB라서 올리지 않았습니다.

읽는 법:

```python
import pandas as pd

df = pd.read_csv("llard/results/topk/ml1m/llard_head_drop-BPR-s1.csv.gz", dtype=str)
topk = dict(zip(df["user_id"], df["items"].str.split(" ")))   # {user_id: [item_id, ...] 20개}
```

ML-1M id는 숫자처럼 보이므로 `dtype=str`로 읽어야 팀 데이터와 맞습니다.

### 들어 있는 run

GitHub는 큰 저장소를 받기 어려워서 전체를 올리지 않았습니다. 108개를 모두 만들면 약 884 MB입니다(Amazon 데이터셋은 파일 하나가 8~14 MB). 그래서 400 MB 안에서 아래 63개만 올렸습니다. 모두 약 377 MB입니다.

| 데이터셋 | seed | 방법 | 백본 | 개수 |
| --- | --- | --- | --- | --- |
| `ml1m` | 1, 2, 3 | 3개 모두 | 3개 모두 | 27 |
| `amazon_video_games` | 1, 2 | 3개 모두 | 3개 모두 | 18 |
| `amazon_cds_and_vinyl` | 1 | 3개 모두 | 3개 모두 | 9 |
| `amazon_baby_products` | 1 | 3개 모두 | 3개 모두 | 9 |

빠진 run(Video Games seed 3, CDs and Vinyl과 Baby Products의 seed 2, 3)의 지표는 `all_runs.csv`에 모두 있습니다. 추천 목록이 필요하면 Bonwoo의 서버에서 같은 형식으로 바로 만들 수 있습니다.

### 검증

올린 파일과 올리지 않은 파일 108개 모두 아래를 확인했습니다.

- 유저 집합이 `data/<ds>/train.csv`의 유저 집합과 같습니다.
- 유저마다 서로 다른 아이템이 정확히 20개입니다.
- 무작위 유저 500명의 목록이 원본 `topk.csv`의 1~20위와 같습니다.
- 이 파일과 `data/<ds>/test.csv`로 다시 계산한 recall@20이 `all_runs.csv` 값과 같습니다.
