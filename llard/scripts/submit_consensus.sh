#!/usr/bin/env bash
# Consensus edit experiment, seed 1: teacher signal per dataset, then
# 3 methods x 4 datasets x 3 backbones = 36 runs (at most 4 GPUs at once),
# then the collection. Resubmitting submits only what is missing.
#   bash llard/scripts/submit_consensus.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source llard/scripts/env.sh >/dev/null
DATASETS=(ml1m amazon_video_games amazon_cds_and_vinyl amazon_baby_products)
METHODS=(consensus_swap consensus_drop teacher_tail_add)
mkdir -p logs/consensus logs/llard/queue
deps=()
for ds in "${DATASETS[@]}"; do
    if ! { [[ -f data/$ds/llard/teacher_s1/tail_cands.csv ]] && head -1 data/$ds/llard/teacher_s1/tail_cands.csv | grep -q item_has_profile; }; then
        deps+=("$(sbatch --parsable llard/scripts/teacher.sbatch "$ds")")
    fi
done
todo=$($PY_REC llard/scripts/run_queue.py --datasets "${DATASETS[@]}" --methods "${METHODS[@]}" --seeds 1 --todo_indices)
dep=""
[[ ${#deps[@]} -gt 0 ]] && dep="--dependency=afterok:$(IFS=:; echo "${deps[*]}")"
train=""
if [[ -n $todo ]]; then
    # The account caps CPUs at 6 in total, so one CPU per task lets 4 run at once.
    train=$(sbatch --parsable $dep --cpus-per-task=1 --job-name=cons-train --output=logs/consensus/slurm-%x-%A_%a.out \
        --array="${todo}%4" llard/scripts/train_array.sbatch "${DATASETS[@]}" -- --methods "${METHODS[@]}" --seeds 1)
fi
coll=$(sbatch --parsable ${train:+--dependency=afterany:$train} llard/scripts/consensus_collect.sbatch)
log=logs/consensus/submitted_$(date +%Y%m%d_%H%M%S).txt
echo "teacher=${deps[*]:-none} train=${train:-none} (tasks $todo) collect=$coll" | tee "$log"
