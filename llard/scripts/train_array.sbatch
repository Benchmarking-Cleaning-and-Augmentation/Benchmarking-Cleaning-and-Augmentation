#!/usr/bin/env bash
#SBATCH --job-name=llard-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/llard/slurm-%x-%A_%a.out

# One training run on ONE GPU: array element i runs the i-th task of
# llard/scripts/run_queue.py's ordered list (baseline, llard_head_drop,
# head_random_drop x BPR / LightGCN / SASRec, seed 1 first). Submitted
# throttled to 4 (--array=0-<N-1>%4): a run starts as soon as one GPU is free,
# at most 4 at once. Finished runs are skipped.
#
#   N=$($PY_REC llard/scripts/run_queue.py --datasets ml1m amazon_video_games --count)
#   sbatch --array=0-$((N-1))%4 llard/scripts/train_array.sbatch ml1m amazon_video_games
#   sbatch --array=0-9%4 llard/scripts/train_array.sbatch ml1m -- --seeds 2 3
set -euo pipefail
source llard/scripts/env.sh

DATASETS=()
while [[ $# -gt 0 && $1 != "--" ]]; do DATASETS+=("$1"); shift; done
[[ ${1:-} == "--" ]] && shift
echo "job=${SLURM_JOB_ID:-local} array=${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-} gpu=${CUDA_VISIBLE_DEVICES:-} datasets=${DATASETS[*]} extra=$*"
mkdir -p logs/llard/queue
$PY_REC llard/scripts/run_queue.py --datasets "${DATASETS[@]}" --task_index "${SLURM_ARRAY_TASK_ID:-0}" "$@"
