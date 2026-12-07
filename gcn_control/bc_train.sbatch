#!/usr/bin/env bash
#SBATCH --job-name=bc-lgcn
#SBATCH --partition=gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=36:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm-%x-%A_%a.out

# Budget-curve training: one array task per line of grid_jobs.txt
#   "<dataset> <run_name> [run_backbone extra args]"
# Same team pipeline as ../lgcn_baseline.sbatch (RecBole LightGCN, config/lightgcn.yaml, evaluate.py),
# then a re-score with the ORIGINAL train+valid mask (fixed_mask_eval.py) into results/bc_fixed_mask/<run>.csv.
# Usage (from ~/DS535_RecSys/team/budget_curve):  sbatch --array=1-N%8 bc_train.sbatch [grid_jobs.txt]
set -euo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
HERE=/home/esther/DS535_RecSys/team/budget_curve
export BC_ROOT=/home/esther/DS535_RecSys/team/repo-coserec
JOBS=${1:-$HERE/grid_jobs.txt}
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$JOBS")
read -r DATASET RUN EXTRA <<<"$LINE"
PY=/home/esther/DS535_RecSys/team/.recsys/bin/python
cd $BC_ROOT
echo "job_id=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID host=$(hostname) cuda=${CUDA_VISIBLE_DEVICES:-} dataset=$DATASET run=$RUN extra=$EXTRA"
nvidia-smi -L || true
if [ ! -f runs/$RUN/topk.csv ]; then
  # shellcheck disable=SC2086
  $PY src/run_backbone.py --data data/$DATASET --run runs/$RUN --backbone LightGCN --topk 50 \
      --config config/lightgcn.yaml --device cuda $EXTRA
fi
$PY src/evaluate.py --data data/$DATASET --run runs/$RUN --results results/results.csv --ks 10 20 50
mkdir -p results/bc_fixed_mask
$PY $HERE/fixed_mask_eval.py --dataset $DATASET --runs runs/$RUN --mask both --device cuda --out results/bc_fixed_mask/$RUN.csv
echo "done $RUN"
