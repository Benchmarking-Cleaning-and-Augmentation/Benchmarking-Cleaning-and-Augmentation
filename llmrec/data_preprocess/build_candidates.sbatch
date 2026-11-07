#!/usr/bin/env bash
#SBATCH --job-name=llmrec-cand
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%x-%j.out

# Submit from esther/LLMRec:  mkdir -p logs && sbatch data_preprocess/build_candidates.sbatch [data_dir]
set -euo pipefail

echo "job_id=$SLURM_JOB_ID host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L

../.llmrec/bin/python data_preprocess/build_candidates.py --data_dir "${1:-data/video_games}" --device cuda:0
