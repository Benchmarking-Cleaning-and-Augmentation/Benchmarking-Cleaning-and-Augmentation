#!/usr/bin/env bash
# CoSeRec A100 원샷 실행 헬퍼 (Youngmin Im)
#
# 서버에서:
#   git clone <repo> && cd <repo> && git checkout method/coserec
#   git pull && bash coserec_a100.sh
#
# 기본: coserec(insert+substitute) 을 ML-1M + Amazon Video Games 두 데이터셋에서
#       BPR, LightGCN, SASRec 백본으로 돌리고 채점.
#
# 데이터셋 고르기 : DATASETS="ml1m" bash coserec_a100.sh          # ML-1M 만
#                   DATASETS="amazon_video_games" bash ...         # Amazon 만
# 백본 줄이기     : BACKBONES="BPR LightGCN" bash ...
# baseline 같이   : METHODS="baseline coserec" bash ...   (보통은 coserec 만 — 네 담당)
set -euo pipefail

# python 이 없고 python3 만 있는 서버 대응
PY="${PY:-$(command -v python || command -v python3)}"
PIP="$PY -m pip"

DATASETS="${DATASETS:-ml1m}"   # Amazon 은 coserec_amazon.sh 로 병렬 실행 (A100 놀지 않게)
BACKBONES="${BACKBONES:-BPR LightGCN SASRec}"
METHODS="${METHODS:-coserec}"   # 네 담당은 coserec 뿐. baseline 은 윤지 몫(이미 돌려둠).
BUDGET_FRAC="${BUDGET_FRAC:-0.05}"
SEED="${SEED:-1}"

echo "========================================"
echo " DATASETS  = $DATASETS"
echo " BACKBONES = $BACKBONES"
echo " METHODS   = $METHODS"
echo " budget    = $BUDGET_FRAC   seed = $SEED"
echo "========================================"

echo "== 1) 의존성 설치 =="
# A100 은 CUDA 12.x. 서버 CUDA 가 다르면 https://pytorch.org/get-started/locally/ 참고.
$PIP install torch --index-url https://download.pytorch.org/whl/cu121
$PIP install -r requirements.txt --no-deps
$PIP install -r requirements-runtime.txt
# RecBole 가 바닥 서버에서 import 하는 선택적 의존성 (Colab 엔 기본 설치됨)
$PIP install psutil tabulate thop plotly

prepare_ml1m() {
  if [ ! -f data/ml1m/train.csv ]; then
    mkdir -p data/raw/ml
    (cd data/raw/ml && wget -q https://files.grouplens.org/datasets/movielens/ml-1m.zip \
       && unzip -q -o ml-1m.zip)
    "$PY" src/prepare_data.py --raw data/raw/ml/ml-1m/ratings.dat --out data/ml1m
  fi
  "$PY" check_reference.py --data data/ml1m --data_only
}

prepare_amazon() {
  if [ ! -f data/amazon_video_games/train.csv ]; then
    local CAT=Video_Games
    local BASE=https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/last_out_w_his
    mkdir -p data/raw/amazon
    for S in train valid test; do
      wget -q -O "data/raw/amazon/$CAT.$S.csv.gz" "$BASE/$CAT.$S.csv.gz"
    done
    "$PY" src/prepare_presplit.py \
      --train data/raw/amazon/$CAT.train.csv.gz \
      --valid data/raw/amazon/$CAT.valid.csv.gz \
      --test  data/raw/amazon/$CAT.test.csv.gz \
      --out   data/amazon_video_games
  fi
}

for DS in $DATASETS; do
  echo "== 2) 데이터 준비: $DS =="
  case "$DS" in
    ml1m)               prepare_ml1m ;;
    amazon_video_games) prepare_amazon ;;
    *) echo "모르는 데이터셋: $DS (ml1m | amazon_video_games)"; exit 1 ;;
  esac

  echo "== 3) 학습: $DS (resumable: 끝난 run 은 건너뜀) =="
  "$PY" run_grid.py --data "data/$DS" --methods $METHODS --backbones $BACKBONES \
      --seeds "$SEED" --budget_frac "$BUDGET_FRAC" --device cuda --quiet

  echo "== 4) 채점: $DS =="
  "$PY" src/evaluate.py --data "data/$DS" --run runs/* --results results/results.csv
done

echo "========================================"
echo " 완료. results/results.csv"
echo "========================================"
"$PY" - <<'PY'
import pandas as pd
df = pd.read_csv("results/results.csv")
def ds(p):  # data_dir 에서 데이터셋 이름만
    return str(p).rstrip("/").split("/")[-1]
df["dataset"] = df["data_dir"].map(ds) if "data_dir" in df.columns else ""
cols = ["dataset", "backbone", "method", "recall@20", "ndcg@20",
        "arp@20", "gini@20", "coverage@20", "tail_recall@20"]
cols = [c for c in cols if c in df.columns]
print(df.sort_values([c for c in ["dataset","backbone","method"] if c in df.columns])[cols]
        .to_string(index=False))
PY
