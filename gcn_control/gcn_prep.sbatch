#!/usr/bin/env bash
#SBATCH --job-name=gcn-prep
#SBATCH --partition=gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Teacher scores for seeds 2,3 of the Amazon datasets (ml1m already has them), then the GCN-control grid
# for seeds 2,3 and its training array. Submit from ~/DS535_RecSys/team/budget_curve.
set -euo pipefail
HERE=/home/esther/DS535_RecSys/team/budget_curve
export BC_ROOT=/home/esther/DS535_RecSys/team/repo-coserec
PY=/home/esther/DS535_RecSys/team/.recsys/bin/python
cd $HERE
for ds in amazon_video_games amazon_baby_products amazon_cds_and_vinyl; do
  for seed in 2 3; do
    if [ ! -f $BC_ROOT/data/$ds/llard/teacher_s$seed/edge_pct.csv ]; then
      echo "=== teacher $ds seed $seed $(date)"
      $PY teacher_scores.py --dataset $ds --seed $seed --device cuda --n_cands 60 --run $BC_ROOT/runs/$ds-baseline-LightGCN-s$seed
    fi
  done
done
echo "=== grid seeds 2 3 $(date)"
$PY make_gcn_grid.py --seeds 2 3 --jobs gcn_jobs_s2_3.txt
N=$(wc -l < gcn_jobs_s2_3.txt)
jid=$(sbatch --parsable -J gcn-ctrl-s23 --array=1-$N bc_train.sbatch $HERE/gcn_jobs_s2_3.txt)
echo "submitted training array $jid ($N tasks) $(date)"
echo "gcn-ctrl-s23=$jid" >> gcn_jobs.txt
