#!/usr/bin/env bash
#SBATCH --job-name=cons-teacher
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/consensus/slurm-%x-%j.out

# Teacher signal of the consensus edit for one dataset and seed (llard/teacher_scores.py).
#   sbatch llard/scripts/teacher.sbatch amazon_video_games [SEED, default 1]
set -euo pipefail
source llard/scripts/env.sh
DS=$1
SEED=${2:-1}
T=data/$DS/llard/teacher_s$SEED/tail_cands.csv
if [[ -f $T ]] && grep -q item_has_profile <(head -1 "$T"); then
    echo "teacher for $DS seed $SEED exists"; exit 0
fi
$PY_REC llard/teacher_scores.py --dataset "$DS" --seed "$SEED" --device cuda
