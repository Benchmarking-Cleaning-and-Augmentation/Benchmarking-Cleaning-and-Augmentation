#!/usr/bin/env bash
# Baby Products random_drop x SASRec extra seeds (2 then 3), strictly sequential and resumable.
# Usage: nohup experiments/baby_products/results/extension_K_seed2/run_chain_K.sh > /dev/null 2>&1 < /dev/null &
#
# Same frozen code and settings as seed 1 (max 300 epochs, eval_step 5, stopping_step 4, budget 5%, one training at a time);
# only the seed changes (edit draw + model init/sampling), via run_experiments.py --shard K --seed N. Seed 1 is never touched.
# Needs the sequences.py patch from results/session_G/code-change (see code-change/ here) so users whose whole train history
# was removed are still evaluated. jemalloc keeps CE training from page-faulting; it is an environment change only.
# A seed that is not `completed` restarts from epoch 0 (no mid-training resume). The earlier attempt's log is kept as
# <run>.attemptN-interrupted.log and is never used as a result. One chain per machine (flock) and no other training running.
set -u
cd "$(dirname "$0")/../../../.."
ROOT=$PWD; B=$ROOT/runs/baby_products; mkdir -p "$B/logs"
exec 9>"$B/.chain-K.lock"; flock -n 9 || { echo "another K chain holds the lock"; exit 1; }
if pgrep -f "run_backbone.py|run_experiments.py|run_seed" | grep -vx "$$" >/dev/null; then echo "another training process is running on this machine"; exit 1; fi
source "$ROOT/.venv/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2
export MALLOC_CONF="oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1"
CHAIN=$B/chain-K.log
echo "$(date -u +%FT%TZ) chain start (jemalloc: $LD_PRELOAD)" >> "$CHAIN"
done_state() { python - "$B/training-status.json" "$1" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); sys.exit(0 if d['runs'].get(sys.argv[2],{}).get('state')=='completed' else 1)
PY
}
for s in 2 3; do
  name=random_drop-5pct-SASRec-s$s
  if [ -f "$B/training-status.json" ] && done_state "$name"; then echo "$(date -u +%FT%TZ) SKIP $name already completed" >> "$CHAIN"; continue; fi
  log=$B/logs/$name.log
  if [ -s "$log" ]; then
    n=1; while [ -e "$B/logs/$name.attempt$n-interrupted.log" ]; do n=$((n+1)); done
    mv "$log" "$B/logs/$name.attempt$n-interrupted.log"
    echo "$(date -u +%FT%TZ) kept earlier attempt as $name.attempt$n-interrupted.log; $name restarts from epoch 0" >> "$CHAIN"
  fi
  echo "$(date -u +%FT%TZ) START $name" >> "$CHAIN"
  python -u experiments/baby_products/run_experiments.py --shard K --seed "$s" --device cpu >> "$B/queue-K-s$s.log" 2>&1
  if done_state "$name"; then echo "$(date -u +%FT%TZ) COMPLETED $name" >> "$CHAIN"
  else echo "$(date -u +%FT%TZ) FAILED $name (see queue-K-s$s.log); stopping before the next seed" >> "$CHAIN"; exit 1; fi
done
echo "$(date -u +%FT%TZ) chain finished" >> "$CHAIN"
