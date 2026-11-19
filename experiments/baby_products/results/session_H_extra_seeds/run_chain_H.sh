#!/usr/bin/env bash
# Baby Products repeat_add x SASRec, seeds 2 then 3, strictly sequential and resumable.
# Usage: nohup experiments/baby_products/results/session_H_extra_seeds/run_chain_H.sh > /dev/null 2>&1 < /dev/null &
# A seed whose run is not `completed` is restarted from scratch (no mid-training resume); an interrupted attempt keeps
# its log, with a "=== RESTART <time> ===" line. One chain per machine (flock). Never touches seed 1.
set -u
cd "$(dirname "$0")/../../../.."
ROOT=$PWD; B=$ROOT/runs/baby_products; mkdir -p "$B/logs"
exec 9>"$B/.chain-H.lock"; flock -n 9 || { echo "another H chain holds the lock"; exit 1; }
source "$ROOT/.venv/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2
export MALLOC_CONF="oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1"
CHAIN=$B/chain-H.log
echo "$(date -u +%FT%TZ) chain start (jemalloc: $LD_PRELOAD)" >> "$CHAIN"
for s in 2 3; do
  name=repeat_add-5pct-SASRec-s$s
  if python - "$B/training-status.json" "$name" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); sys.exit(0 if d['runs'].get(sys.argv[2],{}).get('state')=='completed' else 1)
PY
  then echo "$(date -u +%FT%TZ) SKIP $name already completed" >> "$CHAIN"; continue; fi
  log=$B/logs/$name.log
  [ -s "$log" ] && echo "=== RESTART $(date -u '+%F %T') UTC: earlier attempt did not complete; training restarts from epoch 0 ===" >> "$log"
  echo "$(date -u +%FT%TZ) START $name" >> "$CHAIN"
  python -u experiments/baby_products/run_experiments.py --shard H --seed "$s" --device cpu >> "$B/queue-H-s$s.log" 2>&1
  if python - "$B/training-status.json" "$name" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); sys.exit(0 if d['runs'].get(sys.argv[2],{}).get('state')=='completed' else 1)
PY
  then echo "$(date -u +%FT%TZ) COMPLETED $name" >> "$CHAIN"
  else echo "$(date -u +%FT%TZ) FAILED $name (see queue-H-s$s.log); stopping before the next seed" >> "$CHAIN"; exit 1; fi
done
echo "$(date -u +%FT%TZ) chain finished" >> "$CHAIN"
