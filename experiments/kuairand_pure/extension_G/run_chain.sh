#!/usr/bin/env bash
# Session G seed extension, strictly one training at a time on this machine:
#   wait for the locked Pure seed 1 queue -> Pure uniform_prune SASRec seeds 2, 3 -> Baby uniform_prune SASRec seeds 2, 3.
# Stops at the first failure. Usage: run_chain.sh <pid of the running locked Pure shard G queue>
set -u
cd "$(dirname "$0")/../../.."
QUEUE_PID="${1:?pid of the running Pure shard G queue}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2
export MALLOC_CONF="oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1"
LOG=runs/kuairand_pure/pure-v1/chain-G.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
log "chain start; waiting for Pure queue pid $QUEUE_PID"
while kill -0 "$QUEUE_PID" 2>/dev/null; do sleep 60; done
grep -q "^COMPLETED uniform_prune-SASRec-s1" runs/kuairand_pure/queue-G.log || { log "Pure seed 1 did not complete; chain stops"; exit 1; }
log "Pure seed 1 completed"
for s in 2 3; do
  log "START pure uniform_prune SASRec seed $s"
  .venv-pure/bin/python -u experiments/kuairand_pure/extension_G/run_seed.py --seed "$s" >> "$LOG" 2>&1 || { log "FAILED pure seed $s"; exit 1; }
  log "COMPLETED pure seed $s"
done
for s in 2 3; do
  log "START baby uniform_prune SASRec seed $s"
  .venv/bin/python -u experiments/baby_products/extra_seeds/run_uniform_prune_sasrec_seed.py --seed "$s" 2>&1 | tee -a "$LOG" | grep -q "^COMPLETED uniform_prune-5pct-SASRec-s$s" || { log "FAILED baby seed $s"; exit 1; }
  log "COMPLETED baby seed $s"
done
log "chain finished"
