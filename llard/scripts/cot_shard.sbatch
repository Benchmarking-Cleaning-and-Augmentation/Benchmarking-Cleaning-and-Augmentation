#!/usr/bin/env bash
#SBATCH --job-name=llard-cot
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/llard/slurm-%x-%A_%a.out

# One shard of one CoT step on ONE GPU: its own vLLM server, the users with
# uid % NSHARDS == SLURM_ARRAY_TASK_ID. Submitted as an array throttled to 4
# (--array=0-<NSHARDS-1>%4), so a shard starts as soon as a single GPU is free
# and at most 4 run at once. Resumable like every stage: a rerun skips cached users.
#
#   sbatch --array=0-7%4 llard/scripts/cot_shard.sbatch amazon_video_games step1 8
set -euo pipefail

DATASET=$1
STEP=$2
NSHARDS=$3
source llard/scripts/env.sh
source llard/scripts/serve_llm.sh
trap llm_stop EXIT
export LLARD_SHARD="${SLURM_ARRAY_TASK_ID:-0}/$NSHARDS"
echo "job=${SLURM_JOB_ID:-local} array=${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-} gpu=${CUDA_VISIBLE_DEVICES:-} $DATASET $STEP shard=$LLARD_SHARD"

# A server that fails to come up (e.g. memory not yet released) gets one more try.
llm_start || { llm_stop; sleep 60; llm_start; }
$PY_LLM llard/gen_relation.py --dataset "$DATASET" --stages "$STEP"
echo "[$(date '+%F %T')] shard $LLARD_SHARD of $STEP done"
