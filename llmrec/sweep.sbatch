#!/usr/bin/env bash
#SBATCH --job-name=llmrec-sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%x-%j.out

# Hyperparameter sweep: each config runs with and without the LLM-augmented samples, one after another.
# A config is "NAME:main.py args"; each run saves results/{dataset}_{NAME}_{llmrec|aug0}_top50.npz with
# its best val recall. Graph depth is len(--weight_size) (--layers only repeats one modality hop, no effect).
# Submit from esther/LLMRec:
#   sbatch sweep.sbatch DATASET PATIENCE CONFIG...
#   sbatch sweep.sbatch ml1m 10 "lr5e-4_W3:--lr 5e-4 --weight_size [64,64,64]"
#   compare: python eval_topk.py --dataset ml1m --runs 'lr*'
set -euo pipefail

DATASET=$1
PATIENCE=$2
shift 2

echo "job_id=$SLURM_JOB_ID host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES dataset=$DATASET patience=$PATIENCE configs=$*"
nvidia-smi -L

for config in "$@"; do
    name=${config%%:*}
    read -ra config_args <<< "${config#*:}"
    for variant in llmrec aug0; do
        extra=()
        [[ $variant == aug0 ]] && extra=(--aug_sample_rate=0.0)
        echo "=== ${name}_${variant}"
        ../.llmrec/bin/python main.py --dataset "$DATASET" --early_stopping_patience "$PATIENCE" \
            --run_name "${name}_${variant}" "${config_args[@]}" "${extra[@]}"
    done
done
