#!/usr/bin/env bash
# CoSeRec A100 원샷 실행 헬퍼 (Youngmin Im)
#
# 서버에서:
#   git clone <repo> && cd <repo>
#   git checkout method/coserec
#   bash coserec_a100.sh
#
# 기본: ML-1M 에서 baseline + coserec 을 BPR, LightGCN 으로 돌리고 채점.
# baseline 을 같이 돌리는 건 "같은 GPU 에서 측정한 공정 비교"를 만들기 위해서다
# (기존 baseline 은 Colab T4 측정이라 GPU 가 다르면 끝자리가 ~2% 흔들린다).
#
# SASRec 까지: BACKBONES="BPR LightGCN SASRec" bash coserec_a100.sh
# coserec 만 :  METHODS="coserec" bash coserec_a100.sh
set -euo pipefail

BACKBONES="${BACKBONES:-BPR LightGCN SASRec}"
METHODS="${METHODS:-coserec}"   # 네 담당은 coserec 뿐. baseline 은 윤지 몫(이미 돌려둠).
                                # 같은 GPU 비교가 필요하면 METHODS="baseline coserec".
BUDGET_FRAC="${BUDGET_FRAC:-0.05}"
SEED="${SEED:-1}"

echo "========================================"
echo " BACKBONES = $BACKBONES"
echo " METHODS   = $METHODS"
echo " budget    = $BUDGET_FRAC   seed = $SEED"
echo "========================================"

echo "== 1/4 의존성 설치 =="
# A100 은 CUDA 12.x. 서버 CUDA 가 다르면 https://pytorch.org/get-started/locally/ 참고.
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt --no-deps
pip install -r requirements-runtime.txt
# RecBole 가 바닥 서버에서 import 하는 선택적 의존성 (Colab 엔 기본 설치됨)
pip install psutil tabulate thop plotly

echo "== 2/4 ML-1M 준비 =="
if [ ! -f data/ml1m/train.csv ]; then
  mkdir -p data/raw/ml
  (cd data/raw/ml && wget -q https://files.grouplens.org/datasets/movielens/ml-1m.zip \
     && unzip -q -o ml-1m.zip)
  python src/prepare_data.py --raw data/raw/ml/ml-1m/ratings.dat --out data/ml1m
fi
python check_reference.py --data data/ml1m --data_only

echo "== 3/4 학습 (resumable: 이미 끝난 run 은 건너뜀) =="
python run_grid.py --data data/ml1m --methods $METHODS --backbones $BACKBONES \
    --seeds "$SEED" --budget_frac "$BUDGET_FRAC" --device cuda --quiet

echo "== 4/4 채점 =="
python src/evaluate.py --data data/ml1m --run runs/* --results results/results.csv

echo "========================================"
echo " 완료. results/results.csv"
echo "========================================"
python - <<'PY'
import pandas as pd
df = pd.read_csv("results/results.csv")
cols = ["backbone", "method", "recall@20", "ndcg@20",
        "arp@20", "gini@20", "coverage@20", "tail_recall@20"]
cols = [c for c in cols if c in df.columns]
print(df.sort_values(["backbone", "method"])[cols].to_string(index=False))
PY
