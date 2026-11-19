#!/usr/bin/env bash
# Baby Products uniform_prune x SASRec extra seeds (2 then 3), strictly sequential and resumable.
# Usage: nohup experiments/baby_products/results/extension_G_seed2/run_chain_G.sh > /dev/null 2>&1 < /dev/null &
#
# Same frozen code and settings as seed 1 (max 300 epochs, eval_step 5, stopping_step 4, budget 5%, one training at a time);
# only the seed changes (edit draw + model init/sampling), via apply_methods.py --seed N and run_experiments.py --shard G --seed N.
# Seed 1 is never touched. Needs the sequences.py patch from results/session_G/code-change (copied to code-change/ here) so
# users whose whole train history was removed by pruning are still evaluated (seed 2 removes 4 such users, seed 3 removes 9).
# jemalloc keeps CE training from page-faulting; it is an environment change only.
# A seed that is not `completed` restarts from epoch 0 (no mid-training resume). The earlier attempt's log is kept as
# <run>.attemptN-interrupted.log and is never used as a result. One chain per machine (flock) and no other training running.
set -u
cd "$(dirname "$0")/../../../.."
ROOT=$PWD; B=$ROOT/runs/baby_products; mkdir -p "$B/logs"
exec 9>"$B/.chain-G.lock"; flock -n 9 || { echo "another G chain holds the lock"; exit 1; }
if pgrep -f "run_backbone.py|run_experiments.py|run_seed" | grep -vx "$$" >/dev/null; then echo "another training process is running on this machine"; exit 1; fi
source "$ROOT/.venv/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2
export MALLOC_CONF="oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1"
CHAIN=$B/chain-G.log
echo "$(date -u +%FT%TZ) chain start (jemalloc: $LD_PRELOAD)" >> "$CHAIN"
done_state() { python - "$B/training-status.json" "$1" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); sys.exit(0 if d['runs'].get(sys.argv[2],{}).get('state')=='completed' else 1)
PY
}
for s in 2 3; do
  name=uniform_prune-5pct-SASRec-s$s
  if [ -f "$B/training-status.json" ] && done_state "$name"; then echo "$(date -u +%FT%TZ) SKIP $name already completed" >> "$CHAIN"; continue; fi
  [ -f "$B/interventions/uniform_prune-s$s/train_edited.csv" ] || python experiments/baby_products/apply_methods.py --seed "$s" --methods uniform_prune >> "$CHAIN" 2>&1
  log=$B/logs/$name.log
  if [ -s "$log" ]; then
    n=1; while [ -e "$B/logs/$name.attempt$n-interrupted.log" ]; do n=$((n+1)); done
    mv "$log" "$B/logs/$name.attempt$n-interrupted.log"
    echo "$(date -u +%FT%TZ) kept earlier attempt as $name.attempt$n-interrupted.log; $name restarts from epoch 0" >> "$CHAIN"
  fi
  echo "$(date -u +%FT%TZ) START $name" >> "$CHAIN"
  python -u experiments/baby_products/run_experiments.py --shard G --seed "$s" --device cpu >> "$B/queue-G-s$s.log" 2>&1
  if done_state "$name"; then echo "$(date -u +%FT%TZ) COMPLETED $name" >> "$CHAIN"
  else echo "$(date -u +%FT%TZ) FAILED $name (see queue-G-s$s.log); stopping before the next seed" >> "$CHAIN"; exit 1; fi
done
echo "$(date -u +%FT%TZ) chain finished" >> "$CHAIN"
