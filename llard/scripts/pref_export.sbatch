#!/usr/bin/env bash
#SBATCH --job-name=llard-prefexp
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/llard/slurm-%x-%j.out

# Phase 6 export on CPU: prf_k/usr_prf.pkl and itm_prf.pkl from every shard's
# profile and keyword cache.
#
#   sbatch llard/scripts/pref_export.sbatch amazon_baby_products
set -euo pipefail
source llard/scripts/env.sh
echo "job=${SLURM_JOB_ID:-local} preference export $1"
$PY_LLM llard/gen_preference.py --dataset "$1" --stages export
