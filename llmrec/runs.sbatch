#!/usr/bin/env bash
#SBATCH --job-name=llmrec-runs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%x-%j.out

# Several main.py runs on one dataset, one after another. A run is "RUN_NAME:main.py args" and saves
# results/{dataset}_{RUN_NAME}_top50.npz.
# Submit from esther/LLMRec:
#   sbatch runs.sbatch ml1m_sparse_g1 "final_llmrec_s1:--seed 1 --lr 5e-4" "final_aug0_s1:--seed 1 --aug_sample_rate=0.0"
set -euo pipefail

DATASET=$1
shift

echo "job_id=$SLURM_JOB_ID host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES dataset=$DATASET runs=$*"
nvidia-smi -L

for run in "$@"; do
    name=${run%%:*}
    read -ra run_args <<< "${run#*:}"
    echo "=== $name"
    ../.llmrec/bin/python main.py --dataset "$DATASET" --run_name "$name" "${run_args[@]}"
done
