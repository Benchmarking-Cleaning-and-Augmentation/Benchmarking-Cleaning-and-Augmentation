#!/usr/bin/env bash
# Session G seed extension, strictly one training at a time on this machine:
#   (optionally wait for the locked Pure seed 1 queue) -> Pure uniform_prune SASRec seeds 2, 3
#   -> Baby uniform_prune SASRec seeds 2, 3.
# Resumable: a stage whose result is already completed is skipped, so the chain can simply be started
# again after a container restart (an unfinished run restarts from epoch 1; there is no mid-run resume).
# Stops at the first failure. Usage: run_chain.sh [pid of a running locked Pure shard G queue]
set -u
cd "$(dirname "$0")/../../.."
QUEUE_PID="${1:-0}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2
export MALLOC_CONF="oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1"
LOG=runs/kuairand_pure/pure-v1/chain-G.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
log "chain start; queue pid $QUEUE_PID"
if [ "$QUEUE_PID" != "0" ]; then
  while kill -0 "$QUEUE_PID" 2>/dev/null; do sleep 60; done
  grep -q "^COMPLETED uniform_prune-SASRec-s1" runs/kuairand_pure/queue-G.log || { log "Pure seed 1 did not complete; chain stops"; exit 1; }
fi
pure_done() { python3 -c "import json,sys; sys.exit(0 if json.load(open('experiments/kuairand_pure/results/extension_G/uniform_prune-SASRec-s$1.manifest.json')).get('state')=='completed' else 1)" 2>/dev/null; }
baby_done() { python3 -c "import json,sys; e=json.load(open('runs/baby_products/training-status-seed-extension.json'))['runs']['uniform_prune-5pct-SASRec-s$1']; sys.exit(0 if e.get('state')=='completed' else 1)" 2>/dev/null && [ -f "runs/baby_products/results/uniform_prune-5pct-SASRec-s$1.csv" ]; }
for s in 2 3; do
  if pure_done "$s"; then log "SKIP pure seed $s (already completed)"; continue; fi
  log "START pure uniform_prune SASRec seed $s"
  .venv-pure/bin/python -u experiments/kuairand_pure/extension_G/run_seed.py --seed "$s" >> "$LOG" 2>&1 || { log "FAILED pure seed $s"; exit 1; }
  log "COMPLETED pure seed $s"
done
for s in 2 3; do
  if baby_done "$s"; then log "SKIP baby seed $s (already completed)"; continue; fi
  log "START baby uniform_prune SASRec seed $s"
  .venv/bin/python -u experiments/baby_products/extra_seeds/run_uniform_prune_sasrec_seed.py --seed "$s" 2>&1 | tee -a "$LOG" | grep -q "^COMPLETED uniform_prune-5pct-SASRec-s$s" || { log "FAILED baby seed $s"; exit 1; }
  log "COMPLETED baby seed $s"
done
log "chain finished"
