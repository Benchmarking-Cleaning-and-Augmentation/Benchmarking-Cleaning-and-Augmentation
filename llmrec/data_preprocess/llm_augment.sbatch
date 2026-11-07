#!/usr/bin/env bash
#SBATCH --job-name=llmrec-aug
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm-%x-%j.out

# Submit from esther/LLMRec:
#   sbatch data_preprocess/llm_augment.sbatch DATA_DIR DOMAIN [extra llm_augment.py args]
#   sbatch data_preprocess/llm_augment.sbatch data/ml1m movie
#   sbatch data_preprocess/llm_augment.sbatch data/video_games game
#   test: sbatch data_preprocess/llm_augment.sbatch data/ml1m movie --limit_users 1000 --out_dir data/_test_ml1m
set -euo pipefail

DATA_DIR=$1
DOMAIN=$2
shift 2

echo "job_id=$SLURM_JOB_ID host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L

# DeepGEMM JIT needs nvcc >= 12.9, the server has 12.8; vLLM falls back to its other FP8 kernels
export VLLM_USE_DEEP_GEMM=0
# FlashInfer JIT-compiles its sampler with ninja + nvcc; use torch sampling instead, and keep the
# venv's ninja and the system CUDA on PATH for any other JIT kernels
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH=$(realpath ../.vllm/bin):/usr/local/cuda-12.8/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.8

# -s keeps the venv symlink (resolving it would give the system python without the venv packages)
PY=$(realpath -s ../.vllm/bin/python)
$PY data_preprocess/llm_augment.py --data_dir "$DATA_DIR" --domain "$DOMAIN" "$@"

# embeddings go next to the LLM outputs (--out_dir when given)
OUT_DIR=$DATA_DIR
args=("$@")
for ((k = 0; k < ${#args[@]}; k++)); do
    [[ ${args[k]} == --out_dir ]] && OUT_DIR=${args[k + 1]}
done
cd data_preprocess && $PY embed_augmented.py --data_dir "../$OUT_DIR" --domain "$DOMAIN"
