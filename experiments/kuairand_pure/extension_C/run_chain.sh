#!/usr/bin/env bash
# Session C seed extension, strictly one training at a time on this machine:
#   wait for the locked Pure seed 1 queue -> Pure random_add BPR/LightGCN seeds 2, 3 -> Baby random_add BPR/LightGCN seeds 2, 3.
# Stops at the first failure. Resumable: completed runs are skipped, so after a machine restart just run it again.
# Usage: run_chain.sh <pid of the running locked Pure shard C queue | 0 when no queue is running>
set -u
cd "$(dirname "$0")/../../.."
QUEUE_PID="${1:?pid of the running Pure shard C queue}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
LOG=runs/kuairand_pure/pure-v1/chain-C.log
mkdir -p "$(dirname "$LOG")"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
log "chain start; waiting for Pure queue pid $QUEUE_PID"
[ "$QUEUE_PID" != 0 ] && while kill -0 "$QUEUE_PID" 2>/dev/null; do sleep 60; done
for m in BPR LightGCN; do
  grep -q "^COMPLETED random_add-$m-s1" runs/kuairand_pure/queue-C.log || { log "Pure seed 1 $m did not complete; chain stops"; exit 1; }
done
log "Pure seed 1 completed"
for s in 2 3; do
  log "START pure random_add BPR LightGCN seed $s"
  .venv/bin/python -u experiments/kuairand_pure/extension_C/run_seed.py --seed "$s" >> "$LOG" 2>&1 || { log "FAILED pure seed $s"; exit 1; }
  log "COMPLETED pure seed $s"
done
log "START baby random_add BPR LightGCN seeds 2 3"
.venv/bin/python -u experiments/baby_products/run_extra_seeds.py --seeds 2 3 --device cpu >> "$LOG" 2>&1 || { log "FAILED baby seeds"; exit 1; }
for s in 2 3; do
  for m in BPR LightGCN; do
    grep -q "^COMPLETED random_add-5pct-$m-s$s" "$LOG" || { log "baby $m seed $s not completed"; exit 1; }
  done
done
log "chain finished"
