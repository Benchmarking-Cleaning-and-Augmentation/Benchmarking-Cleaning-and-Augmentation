#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/paper/slurm-%x-%j.out
# Seed-1 LightGCN runs that the paper tables were missing, one GPU per dataset.
#   sbatch --job-name=pap-ml --time=08:00:00 llard/scripts/paper_extra.sbatch ml1m random_add uniform_prune coserec_insert
#   sbatch --job-name=pap-vg --time=12:00:00 llard/scripts/paper_extra.sbatch amazon_video_games random_add
# ML-1M runs are then re-scored with the original train plus valid mask.
set -euo pipefail
source llard/scripts/env.sh
DS=$1; shift
$PY_REC llard/scripts/run_queue.py --datasets "$DS" --methods "$@" --backbones LightGCN --seeds 1 --max_gpus 1
if [[ $DS == ml1m ]]; then
    runs=(); for m in "$@"; do runs+=("runs/ml1m/$m-5pct-LightGCN-s1"); done
    $PY_REC llard/analysis/fixed_mask_eval.py --dataset ml1m --mask both --device cuda \
        --out results/consensus/fixed_mask_ml1m_paper_extra.csv --runs "${runs[@]}"
fi
