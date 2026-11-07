#!/usr/bin/env bash
#SBATCH --job-name=llmrec-main
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%x-%j.out

# Stage 2: train and evaluate LLMRec. Submit from esther/LLMRec:
#   sbatch main.sbatch --dataset ml1m
#   sbatch main.sbatch --dataset video_games
#   ablations, e.g.: sbatch main.sbatch --dataset ml1m --aug_sample_rate=0.0
set -euo pipefail

echo "job_id=$SLURM_JOB_ID host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES args=$*"
nvidia-smi -L

../.llmrec/bin/python main.py "$@"
