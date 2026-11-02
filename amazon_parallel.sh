#!/usr/bin/env bash
# Amazon Video Games: 백본 3개를 동시에 돌리고, 다 끝나면 전체를 다시 채점한다.
#
#   setsid nohup bash amazon_parallel.sh > amazon_parallel.log 2>&1 &
#
# 주의 (2026-11-02 A100 실측): 전체 랭킹 검증(9.5만 유저 × 2.5만 아이템)이 GPU 를
# 꽉 써서, 3개를 같이 돌리면 검증 1회가 230s → 640s 로 느려진다. 총 소요 시간 이득은
# 거의 없었다. GPU 가 여러 장이거나 학습 비중이 큰 설정일 때만 의미가 있다.
# 순차 실행은 coserec_amazon.sh.
#
# run_grid 가 백본마다 따로 떠서 각자 results 파일에 append 하므로(읽고-합치고-쓰기)
# 동시에 끝나면 행이 빠질 수 있다. 그래서 마지막에 runs_amazon/* 를 새로 채점한다.
cd "$(dirname "$0")"
PY="${PY:-$(command -v python || command -v python3)}"
BACKBONES="${BACKBONES:-BPR LightGCN SASRec}"
RESULTS="${RESULTS:-results/results_amazon.csv}"
COMMON=(--data data/amazon_video_games --methods coserec --seeds 1 --budget_frac 0.05
        --device cuda --quiet --runs runs_amazon --logs logs_amazon
        --results "$RESULTS" --eval_step 5 --stopping_step 4)

echo "start $(date +%T)"
pids=()
for b in $BACKBONES; do
  "$PY" run_grid.py "${COMMON[@]}" --backbones "$b" > "amazon_grid_${b,,}.log" 2>&1 &
  pids+=($!)
  sleep 20   # 증강 단계가 동시에 디스크를 두드리지 않게 엇갈림
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "grids done (any failure: $status) $(date +%T)"

[ -f "$RESULTS" ] && mv "$RESULTS" "${RESULTS%.csv}.partial.csv"
"$PY" src/evaluate.py --data data/amazon_video_games --run runs_amazon/* --results "$RESULTS"
echo "FINAL EXIT=$? $(date +%T)"
