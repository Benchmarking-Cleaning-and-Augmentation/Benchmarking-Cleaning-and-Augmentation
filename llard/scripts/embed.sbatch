#!/usr/bin/env bash
#SBATCH --job-name=llard-embed
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=logs/llard/slurm-%x-%j.out

# Phase 7 on ONE GPU: Qwen3-Embedding-8B over profile || keywords of every
# user and item -> prf_k/usr_emb_np.pkl, itm_emb_np.pkl.
#
#   sbatch llard/scripts/embed.sbatch amazon_baby_products
set -euo pipefail
source llard/scripts/env.sh
echo "job=${SLURM_JOB_ID:-local} gpu=${CUDA_VISIBLE_DEVICES:-} embed $1"
$PY_LLM llard/embed.py --dataset "$1"
