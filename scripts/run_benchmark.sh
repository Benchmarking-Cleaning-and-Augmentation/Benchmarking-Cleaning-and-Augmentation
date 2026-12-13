#!/usr/bin/env bash
# Reproduce the LightGCN benchmark on one dataset.
#
#   bash scripts/run_benchmark.sh ml1m
#   SEEDS="1" bash scripts/run_benchmark.sh amazon_video_games
#
# Prerequisites (see README.md):
#   data/<dataset>/            prepared with src/prepare_data.py or src/prepare_presplit.py
#   data/<dataset>/llard/      LLM knowledge from llard/build_knowledge.sh (LLaRD and LLaRD+GCN methods)
#   .hsd-upstream/             the official HSD code at the pinned revision (hsd method)
# LLMRec is a model-level condition and runs separately (llmrec/README.md).
set -euo pipefail
cd "$(dirname "$0")/.."

DATASET=$1
SEEDS=${SEEDS:-"1 2 3"}
PYTHON=${PYTHON:-python}
DEVICE=${DEVICE:-cuda}
BUDGET=${BUDGET:-0.05}
EXTRA=${EXTRA:-}                  # e.g. "--eval_step 5 --stopping_step 4" for the large Amazon sets
DATA=data/$DATASET
RUNS=runs/$DATASET
RES=results/$DATASET
mkdir -p "$RES"

grid() {  # grid <results file> <methods...>
    local out=$1; shift
    # shellcheck disable=SC2086
    $PYTHON run_grid.py --data "$DATA" --methods "$@" --backbones LightGCN --seeds $SEEDS \
        --budget_frac "$BUDGET" --runs "$RUNS" --results "$out" --device "$DEVICE" --quiet $EXTRA
}

# 1. Unchanged-data baseline. It is also the teacher of the LLaRD+GCN edits.
grid "$RES/baseline.csv" baseline

# 2. Cleaning (remove), augmentation (add) and random controls.
grid "$RES/edits.csv" uniform_prune head_random_drop llard_head_drop random_add coserec_insert
if [[ -d .hsd-upstream || -n "${HSD_REPO:-}" ]]; then
    grid "$RES/hsd.csv" hsd
fi

# 3. Teacher scores from the baseline checkpoints, then the LLaRD+GCN edits.
for s in $SEEDS; do
    if [[ ! -f $DATA/llard/teacher_s$s/tail_cands.csv ]]; then
        $PYTHON llard/teacher_scores.py --dataset "$DATASET" --seed "$s" --device "$DEVICE"
    fi
done
grid "$RES/ours.csv" consensus_drop teacher_tail_add consensus_swap

# 4. GCN-only controls with the removal count of the matching LLaRD+GCN run
#    (consensus can remove fewer than the budget when too few interactions qualify).
TAG=$($PYTHON -c "import sys; print(f'{float(sys.argv[1]) * 100:g}pct')" "$BUDGET")
for s in $SEEDS; do
    n=$($PYTHON -c "import json,sys; print(json.load(open(sys.argv[1]))['n_edits_actual'])" \
        "$RUNS/consensus_drop-$TAG-LightGCN-s$s/manifest.json")
    # shellcheck disable=SC2086
    $PYTHON run_grid.py --data "$DATA" --methods gcn_drop gcn_swap --backbones LightGCN --seeds "$s" \
        --budget "$n" --runs "$RUNS" --results "$RES/gcn_control.csv" --device "$DEVICE" --quiet $EXTRA
done

# 5. Re-score every run with the ORIGINAL train + valid as the history mask.
#    This matters on MovieLens-1M (many test items per user); on the Amazon
#    datasets the two masks differ by about 0.1 % of Recall.
$PYTHON analysis/fixed_mask_eval.py --dataset "$DATASET" --mask original --device "$DEVICE" \
    --out "$RES/original_mask.csv" --runs "$RUNS"/*-LightGCN-s*

# 6. Relative changes versus the baseline of the same seed.
$PYTHON analysis/summarize.py --scores "$RES/original_mask.csv" --out "$RES/summary.md"
