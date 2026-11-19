#!/usr/bin/env bash
# Session J chain, strictly one training at a time on this machine, resumable (finished steps are skipped):
#   Pure coserec(insert-only) x SASRec seed 1 (locked queue) -> Pure seeds 2, 3 (seed_extension) -> Baby coserec x SASRec seeds 2, 3.
# Stops at the first failure. Rerun this script after a container restart; unfinished trainings restart from scratch.
#
# Pure seeds 2/3 use seed_extension/run_seed_extension.py, which varies the coserec edit seed as well as the training seed.
# Baby seeds 2/3 use apply_methods.py --seed (insert-only coserec, sub_frac 0) and run_experiments.py --seed.
# These extra seeds are outside the locked pure-v1 protocol and are reported separately from the 18-run audit.
set -u
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2
export MALLOC_CONF="oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1"
PY=.venv/bin/python
LOG=runs/kuairand_pure/pure-v1/chain-J.log
mkdir -p "$(dirname "$LOG")"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

state() {  # state <status.json> <run name> -> prints the run's state or "none"
  $PY - "$1" "$2" <<'PY'
import json, sys
try: print(json.load(open(sys.argv[1]))['runs'].get(sys.argv[2], {}).get('state', 'none'))
except Exception: print('none')
PY
}

S1=experiments/kuairand_pure/results/session_J/status.json
if [ "$(state $S1 coserec-SASRec-s1)" != completed ]; then
  log "START pure coserec SASRec seed 1 (locked queue)"
  $PY -u experiments/kuairand_pure/run_experiments.py --shard J --device cpu >> runs/kuairand_pure/pure-v1/queue-J.log 2>&1
  [ "$(state $S1 coserec-SASRec-s1)" = completed ] || { log "FAILED pure seed 1"; exit 1; }
fi
log "pure seed 1 completed"

for s in 2 3; do
  ST=experiments/kuairand_pure/results/extension_J_seed$s/status.json
  if [ "$(state $ST coserec-SASRec-s$s)" != completed ]; then
    log "START pure coserec SASRec seed $s"
    $PY -I -u experiments/kuairand_pure/seed_extension/run_seed_extension.py --session J --seeds "$s" >> "$LOG" 2>&1
    [ "$(state $ST coserec-SASRec-s$s)" = completed ] || { log "FAILED pure seed $s"; exit 1; }
  fi
  log "pure seed $s completed"
done

for s in 2 3; do
  if ! grep -qs "^COMPLETED coserec-5pct-SASRec-s$s" "runs/baby_products/queue-J-s$s.log"; then
    log "START baby coserec SASRec seed $s"
    $PY experiments/baby_products/apply_methods.py --seed "$s" --methods coserec >> "$LOG" 2>&1 || { log "FAILED baby intervention seed $s"; exit 1; }
    $PY - "$s" <<'PY' || { log "BAD baby coserec edit seed $s"; exit 1; }
import json, sys
m = json.load(open(f'runs/baby_products/interventions/coserec-s{sys.argv[1]}/manifest.json'))
assert m['operator'] == 'insert' and m['sub_frac'] == 0.0 and m['n_edits_actual'] == m['budget_requested'] == 46976, m
assert m['n_train_after'] == m['n_train_before'] + 46976, m
print('baby coserec edit ok', sys.argv[1], m['n_train_after'])
PY
    $PY -u experiments/baby_products/run_experiments.py --shard J --seed "$s" --device cpu > "runs/baby_products/queue-J-s$s.log" 2>&1
    grep -q "^COMPLETED coserec-5pct-SASRec-s$s" "runs/baby_products/queue-J-s$s.log" || { log "FAILED baby seed $s"; exit 1; }
  fi
  log "baby seed $s completed"
done
log "chain finished"
