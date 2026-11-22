#!/usr/bin/env bash
# Session I seed extension, strictly one training at a time on this machine:
#   wait for the locked Pure seed 1 queue -> Pure random_add SASRec seeds 2, 3 -> Baby random_add SASRec seed 2 (seed 3 runs on another machine).
# Stops at the first failure. Usage: run_chain.sh <pid of the running locked Pure shard I queue | none>
# "none" (after a container restart, with seed 1 already completed) skips the wait. Pure seeds use the resumable
# trainer, so a restarted run continues from run/resume.pt; seeds that already completed are skipped.
#
# Pure seeds 2/3 keep the locked seed-1 random_add edit (training seed only), like sessions C and H.
# Baby seeds 2/3 use the shared runner's --seed, which varies the edit seed as well as the backbone
# seed (the same convention session C uses for Baby random_add). The two conventions are reported separately.
set -u
cd "$(dirname "$0")/../../.."
QUEUE_PID="${1:-none}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2
export MALLOC_CONF="oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1"
LOG=runs/kuairand_pure/pure-v1/chain-I.log
mkdir -p "$(dirname "$LOG")" runs/baby_products
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
log "chain start; waiting for Pure queue pid $QUEUE_PID"
[ "$QUEUE_PID" = none ] || while kill -0 "$QUEUE_PID" 2>/dev/null; do sleep 60; done
grep -q "^COMPLETED random_add-SASRec-s1" runs/kuairand_pure/queue-I.log || { log "Pure seed 1 did not complete; chain stops"; exit 1; }
log "Pure seed 1 completed"
pure_done() { python3 -c "import json,sys; sys.exit(0 if json.load(open('runs/kuairand_pure/pure-v1/extension/random_add-SASRec-s$1/manifest.json')).get('state')=='completed' else 1)" 2>/dev/null; }
for s in 2 3; do
  if pure_done "$s"; then log "SKIP pure seed $s (already completed)"; continue; fi
  log "START pure random_add SASRec seed $s"
  .venv-pure/bin/python -u experiments/kuairand_pure/extension_I/run_seed.py --seed "$s" >> "$LOG" 2>&1 || { log "FAILED pure seed $s"; exit 1; }
  log "COMPLETED pure seed $s"
done
# Baby seed 3 is run by a separate machine (experiments/baby_products/TASK_I_SEED3.md); this machine only does seed 2.
for s in 2; do
  log "START baby random_add SASRec seed $s"
  .venv/bin/python experiments/baby_products/apply_methods.py --seed "$s" --methods random_add >> "$LOG" 2>&1 || { log "FAILED baby intervention seed $s"; exit 1; }
  .venv/bin/python -u experiments/baby_products/run_experiments.py --shard I --seed "$s" --device cpu > "runs/baby_products/queue-I-s$s.log" 2>&1
  grep -q "^COMPLETED random_add-5pct-SASRec-s$s" "runs/baby_products/queue-I-s$s.log" || { log "FAILED baby seed $s"; exit 1; }
  log "COMPLETED baby seed $s"
done
log "chain finished"
