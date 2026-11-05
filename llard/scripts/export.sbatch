#!/usr/bin/env bash
#SBATCH --job-name=llard-export
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/llard/slurm-%x-%j.out

# Phase 8 export on CPU: rel_k/*.npy, edge_scores.csv, cot_traces.jsonl,
# stats/relation.json from every shard's CoT cache. (A bash script rather than
# `sbatch --wrap`, which runs /bin/sh where `source` does not exist.)
#
#   sbatch llard/scripts/export.sbatch ml1m
set -euo pipefail
source llard/scripts/env.sh
echo "job=${SLURM_JOB_ID:-local} export $1"
$PY_LLM llard/gen_relation.py --dataset "$1" --stages export
