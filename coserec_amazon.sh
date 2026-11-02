#!/usr/bin/env bash
# CoSeRec Amazon Video Games 실행 — ML-1M 과 같은 A100 에서 "병렬"로 돌리기용.
#
# A100 한 장이 ML-1M 작은 작업만으론 놀기 때문에, 이 스크립트를 두 번째
# 터미널에서 동시에 띄워 남는 연산을 Amazon 에 쓴다.
#
#   (터미널 1)  DATASETS="ml1m" bash coserec_a100.sh
#   (터미널 2)  bash coserec_amazon.sh          <-- 동시에
#
# 전제
#   * data/amazon_video_games/ 가 이미 있어야 한다 (동료 zip 에서 복사해 둘 것).
#     없으면 에러로 멈춘다 — 재다운로드하지 않는다.
#   * 의존성은 coserec_a100.sh 가 이미 깔았다고 가정한다.
#     아직이면 INSTALL_DEPS=1 bash coserec_amazon.sh 로 한 번만.
#
# 결과는 results/results_amazon.csv 에 쓴다 (ML 쪽 results.csv 와 분리해서
# 두 프로세스가 같은 파일에 동시에 쓰는 충돌을 피한다). 마지막에 합치면 된다.
set -euo pipefail

DS=amazon_video_games
BACKBONES="${BACKBONES:-BPR LightGCN SASRec}"
METHODS="${METHODS:-coserec}"
BUDGET_FRAC="${BUDGET_FRAC:-0.05}"
SEED="${SEED:-1}"
RESULTS="${RESULTS:-results/results_amazon.csv}"

if [ "${INSTALL_DEPS:-0}" = "1" ]; then
  echo "== 의존성 설치 =="
  pip install torch --index-url https://download.pytorch.org/whl/cu121
  pip install -r requirements.txt --no-deps
  pip install -r requirements-runtime.txt
  pip install psutil tabulate thop plotly
fi

if [ ! -f "data/$DS/train.csv" ]; then
  echo "ERROR: data/$DS/train.csv 가 없다." >&2
  echo "       동료 zip 의 amazon_video_games 폴더를 data/ 밑에 넣고 다시 실행." >&2
  exit 1
fi

echo "========================================"
echo " Amazon Video Games  (병렬 실행)"
echo " BACKBONES = $BACKBONES   METHODS = $METHODS"
echo " results   -> $RESULTS"
echo "========================================"

echo "== 학습 (resumable: 끝난 run 은 건너뜀) =="
python run_grid.py --data "data/$DS" --methods $METHODS --backbones $BACKBONES \
    --seeds "$SEED" --budget_frac "$BUDGET_FRAC" --device cuda --quiet

echo "== 채점 -> $RESULTS =="
python src/evaluate.py --data "data/$DS" --run runs/${DS}-* --results "$RESULTS"

echo "========================================"
echo " Amazon 완료: $RESULTS"
echo "========================================"
python - "$RESULTS" <<'PY'
import sys, pandas as pd
df = pd.read_csv(sys.argv[1])
cols = ["backbone", "method", "recall@20", "ndcg@20",
        "arp@20", "gini@20", "coverage@20", "tail_recall@20"]
cols = [c for c in cols if c in df.columns]
print(df.sort_values(["backbone", "method"])[cols].to_string(index=False))
PY
