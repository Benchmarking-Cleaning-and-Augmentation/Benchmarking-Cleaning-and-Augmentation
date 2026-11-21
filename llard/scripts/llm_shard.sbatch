#!/usr/bin/env bash
#SBATCH --job-name=llard-llm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/llard/slurm-%x-%A_%a.out

# One shard of some LLM stages on ONE GPU with its own vLLM server: the
# entities (items or users) with id % NSHARDS == SLURM_ARRAY_TASK_ID. Submitted
# as an array, so a shard starts as soon as a single GPU is free. Resumable:
# finished requests are cached and skipped.
#
#   llm_shard.sbatch DATASET NSHARDS SCRIPT STAGE [STAGE ...]
#
#   sbatch --array=0-7 llard/scripts/llm_shard.sbatch amazon_baby_products 8 gen_preference item_profile item_keywords
#   sbatch --array=0-7 llard/scripts/llm_shard.sbatch amazon_baby_products 8 gen_preference user_profile user_keywords
#   sbatch --array=0-7 llard/scripts/llm_shard.sbatch amazon_baby_products 8 gen_relation step1 step2
#
# Stages in one call may only depend on the same entity's earlier stage
# (item_keywords on that item's profile, step2 on that user's step1). A stage
# that reads other entities (user_profile reads every item profile; step3
# reads other users' step1) needs the earlier array to have finished.
set -euo pipefail

DATASET=$1
NSHARDS=$2
SCRIPT=$3
shift 3
source llard/scripts/env.sh
source llard/scripts/serve_llm.sh
trap llm_stop EXIT
export LLARD_SHARD="${SLURM_ARRAY_TASK_ID:-0}/$NSHARDS"
echo "job=${SLURM_JOB_ID:-local} array=${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-} gpu=${CUDA_VISIBLE_DEVICES:-} $DATASET $SCRIPT $* shard=$LLARD_SHARD"

# A server that fails to come up (e.g. memory not yet released) gets one more try.
llm_start || { llm_stop; sleep 60; llm_start; }
# Two passes: the second only retries the requests that failed in the first
# (everything else is cached), so a transient failure does not leave a hole.
for pass in 1 2; do
    echo "[$(date '+%F %T')] pass $pass"
    $PY_LLM "llard/$SCRIPT.py" --dataset "$DATASET" --stages "$@"
done
# A request that still fails is only logged, so the script exits 0 even when a
# dead server failed everything. Stop the chain here in that case: more than
# 1 % (+5) of a stage's requests failing in the last pass fails this task.
$PY_LLM - "data/$DATASET/${LLARD_KDIR:-llard}/stats" "${SLURM_ARRAY_TASK_ID:-0}" "$@" <<'PY'
import json, sys
from pathlib import Path
stats, shard, stages = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
bad = False
for stage in stages:
    path = stats / f"{stage}.s{shard}.json"
    if not path.exists():
        print(f"CHECK {stage}: no stats file {path}"); bad = True; continue
    last = json.loads(path.read_text())["runs"][-1]
    n, failed = last["n_jobs"], last["n_failed"]
    ok = failed <= 0.01 * n + 5
    print(f"CHECK {stage}: {n} jobs, {failed} still failed -> {'ok' if ok else 'TOO MANY FAILURES'}")
    bad |= not ok
sys.exit(1 if bad else 0)
PY
echo "[$(date '+%F %T')] shard $LLARD_SHARD of $* done"
