#!/usr/bin/env bash
#SBATCH --job-name=cons-collect
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/consensus/slurm-%x-%j.out
set -uo pipefail
source llard/scripts/env.sh
$PY_REC llard/analysis/consensus_collect.py
