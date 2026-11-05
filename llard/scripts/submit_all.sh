#!/usr/bin/env bash
# Submit the whole head drop experiment as 1-GPU SLURM jobs, at most MAXPAR at once.
#
# Every GPU stage is a SLURM array throttled with %MAXPAR, and the stages are
# chained with afterok so only one of them is active at any time:
#
#   knowledge <ds>  1 GPU   data prep, profiles + keywords, embeddings
#                           (knowledge.sbatch with STOP_AFTER_EMBED=1)
#   step1..4 <ds>   array of NSHARDS 1-GPU shards, own vLLM server each
#   export <ds>     CPU     -> data/<ds>/llard/edge_scores.csv
#   ... next dataset ...
#   train           array, one run_grid.py run per element (run_queue.py)
#
# Every stage is resumable: a dataset whose edge_scores.csv exists is skipped,
# and finished training runs are skipped.
#
# Usage, from the repository root:
#   bash llard/scripts/submit_all.sh ml1m amazon_video_games
#   DRY_RUN=1 bash llard/scripts/submit_all.sh ml1m amazon_video_games
#   SKIP_KNOWLEDGE=1 QUEUE_ARGS="--seeds 2 3" bash llard/scripts/submit_all.sh ml1m amazon_video_games
set -euo pipefail

[[ $# -ge 1 ]] || { echo "usage: $0 DATASET [DATASET ...]"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"   # sets PY_REC / PY_LLM, cd to the repository root
mkdir -p logs/llard
MAXPAR=${MAXPAR:-4}
declare -A NSHARDS=([ml1m]=4 [amazon_video_games]=8)

submit() {
    if [[ -n "${DRY_RUN:-}" ]]; then
        echo "sbatch $*" >&2
        echo "$RANDOM"
    else
        sbatch --parsable --kill-on-invalid-dep=yes "$@"
    fi
}
after() { [[ -n "$1" ]] && echo "--dependency=afterok:$1" || true; }

PREV=""
if [[ -z "${SKIP_KNOWLEDGE:-}" ]]; then
    for ds in "$@"; do
        K=data/$ds/llard
        if [[ -f $K/edge_scores.csv && -z "${REDO_KNOWLEDGE:-}" ]]; then
            echo "$ds knowledge already exported ($K/edge_scores.csv), skipped"
            continue
        fi
        n=${NSHARDS[$ds]:-4}
        PREV=$(submit $(after "$PREV") --job-name=llard-prep --gres=gpu:h100:1 --cpus-per-task=6 --mem=80G \
               --time=1-00:00:00 --export=ALL,STOP_AFTER_EMBED=1 llard/scripts/knowledge.sbatch "$ds")
        echo "$ds profiles + keywords + embeddings (1 GPU): $PREV"
        for step in step1 step2 step3 step4; do
            PREV=$(submit $(after "$PREV") --array=0-$((n - 1))%$MAXPAR llard/scripts/cot_shard.sbatch "$ds" "$step" "$n")
            echo "$ds $step ($n shards, <=$MAXPAR GPUs): $PREV"
        done
        PREV=$(submit $(after "$PREV") llard/scripts/export.sbatch "$ds")
        echo "$ds export (CPU): $PREV"
    done
fi

# shellcheck disable=SC2086
N=$($PY_REC llard/scripts/run_queue.py --datasets "$@" ${QUEUE_ARGS:-} --count)
# shellcheck disable=SC2086
TR=$(submit $(after "$PREV") --array=0-$((N - 1))%$MAXPAR llard/scripts/train_array.sbatch "$@" -- ${QUEUE_ARGS:-})
echo "training ($N runs, <=$MAXPAR GPUs): $TR"
echo "watch with: squeue -u $USER   |   logs in logs/llard/"
