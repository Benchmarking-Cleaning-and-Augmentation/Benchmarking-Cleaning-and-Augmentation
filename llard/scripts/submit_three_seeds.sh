#!/usr/bin/env bash
# Submit the 3-seed head drop experiment on four datasets as 1-GPU SLURM jobs.
#
#   108 runs = 4 datasets x {baseline, llard_head_drop, head_random_drop}
#              x {BPR, LightGCN, SASRec} x seeds {1, 2, 3}; finished runs are skipped.
#
# Everything is a 1-GPU job, so work starts whenever a single GPU is free and
# the account's GPU limit (which changes with the number of active users) is
# the only cap. Order of submission = priority (plus --nice on the fillers):
#
#   1. knowledge for each dataset without edge_scores.csv (the critical path,
#      because llard_head_drop on that dataset waits for it):
#        items array   item_profile + item_keywords         (NSHARDS x 1 GPU)
#        users array   user_profile + user_keywords         (after items)
#        pref export   CPU
#        embed         1 GPU        } both after pref export
#        CoT array     step1 + step2 }
#        export        CPU, after embed and CoT -> edge_scores.csv
#      CoT steps 3-4 are not run: the head drop reads only steps 1-2.
#   2. llard_head_drop training on that dataset, after its export.
#   3. fillers at lower priority, runnable at once: baseline and
#      head_random_drop everywhere, llard_head_drop where knowledge exists.
#   4. finalize (CPU) after every training array ends, whatever its state:
#      collects results and writes the LaTeX tables.
#
#   bash llard/scripts/submit_three_seeds.sh            # submit
#   DRY_RUN=1 bash llard/scripts/submit_three_seeds.sh  # print the sbatch commands only
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
mkdir -p logs/llard

ALL=(amazon_cds_and_vinyl amazon_baby_products amazon_video_games ml1m)   # longest first
SEEDS="1 2 3"
NSHARDS=${NSHARDS:-8}
MAXPAR=${MAXPAR:-8}
TRAIN_RES="--cpus-per-task=4 --mem=48G"
LOG=logs/llard/submitted_$(date +%Y%m%d_%H%M%S).txt

submit() {
    if [[ -n "${DRY_RUN:-}" ]]; then
        echo "sbatch $*" >&2
        echo "$RANDOM"
    else
        sbatch --parsable --kill-on-invalid-dep=yes "$@" | cut -d';' -f1
    fi
}
note() { echo "$*" | tee -a "$LOG"; }

HAVE=() NEED=()
for ds in "${ALL[@]}"; do
    if [[ -f data/$ds/llard/edge_scores.csv ]]; then HAVE+=("$ds"); else NEED+=("$ds"); fi
done
note "knowledge ready: ${HAVE[*]:-none} | to generate: ${NEED[*]:-none}"

TRAIN_JOBS=()
train_array() {  # train_array NICE DEPENDENCY -- run_queue args
    local nice=$1 dep=$2; shift 3
    local idx
    idx=$($PY_REC llard/scripts/run_queue.py "$@" --seeds $SEEDS --todo_indices)
    [[ -z $idx ]] && { note "  nothing to run for: $*"; return; }
    local datasets=() rest=()
    local seen=0
    for a in "$@"; do
        if [[ $a == --datasets ]]; then seen=1; continue; fi
        if [[ $seen == 1 && $a != --* ]]; then datasets+=("$a"); else seen=2; rest+=("$a"); fi
    done
    local id
    id=$(submit --nice="$nice" ${dep:+--dependency=$dep} $TRAIN_RES --array="$idx%$MAXPAR" \
         llard/scripts/train_array.sbatch "${datasets[@]}" -- "${rest[@]}" --seeds $SEEDS)
    TRAIN_JOBS+=("$id")
    note "  train $id nice=$nice dep=${dep:-none} tasks=$(echo "$idx" | tr ',' '\n' | wc -l): $*"
}

# 1 + 2. Knowledge chains and the runs that wait for them.
for ds in "${NEED[@]}"; do
    [[ -f data/$ds/llard/items.jsonl ]] || { echo "data/$ds/llard/items.jsonl missing: run llard/prepare.py --dataset $ds"; exit 1; }
    A=$(submit --job-name=llard-items --array=0-$((NSHARDS - 1))%$MAXPAR llard/scripts/llm_shard.sbatch "$ds" "$NSHARDS" gen_preference item_profile item_keywords)
    B=$(submit --job-name=llard-users --dependency=afterok:$A --array=0-$((NSHARDS - 1))%$MAXPAR llard/scripts/llm_shard.sbatch "$ds" "$NSHARDS" gen_preference user_profile user_keywords)
    C=$(submit --dependency=afterok:$B llard/scripts/pref_export.sbatch "$ds")
    D=$(submit --dependency=afterok:$C llard/scripts/embed.sbatch "$ds")
    E=$(submit --job-name=llard-cot --dependency=afterok:$C --array=0-$((NSHARDS - 1))%$MAXPAR llard/scripts/llm_shard.sbatch "$ds" "$NSHARDS" gen_relation step1 step2)
    F=$(submit --dependency=afterok:$D:$E llard/scripts/export.sbatch "$ds")
    note "$ds knowledge: items $A -> users $B -> pref export $C -> embed $D + CoT $E -> export $F"
    # run_queue.py refuses llard_head_drop without edge_scores.csv, so the task
    # list is built from the unconditional task count instead.
    n=$($PY_REC llard/scripts/run_queue.py --datasets "$ds" --methods llard_head_drop --seeds $SEEDS --count)
    id=$(submit --nice=0 --dependency=afterok:$F $TRAIN_RES --array="0-$((n - 1))%$MAXPAR" \
         llard/scripts/train_array.sbatch "$ds" -- --methods llard_head_drop --seeds $SEEDS)
    TRAIN_JOBS+=("$id")
    note "  train $id (llard_head_drop on $ds, $n runs) after export $F"
done

# 3. Fillers.
if [[ ${#NEED[@]} -gt 0 ]]; then
    train_array 100 "" -- --datasets "${NEED[@]}" --methods baseline head_random_drop
fi
if [[ ${#HAVE[@]} -gt 0 ]]; then
    train_array 100 "" -- --datasets "${HAVE[@]}" --methods baseline llard_head_drop head_random_drop
fi

# 4. Collect and write the tables when all training has ended.
dep=$(IFS=:; echo "${TRAIN_JOBS[*]}")
FIN=$(submit --dependency=afterany:$dep llard/scripts/finalize.sbatch)
note "finalize $FIN after ${TRAIN_JOBS[*]}"
note "watch: squeue -u $USER | partial tables any time: bash llard/scripts/finalize.sbatch | job ids in $LOG"
