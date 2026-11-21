#!/usr/bin/env bash
# Baby Products repeat_add x BPR/LightGCN extra seeds (2 then 3), strictly sequential, one training at a time.
# Usage: nohup experiments/baby_products/results/extension_D_seed2/run_chain_D.sh > /dev/null 2>&1 < /dev/null &
#
# Same frozen code and settings as seed 1 (max 300 epochs, eval_step 5, stopping_step 4, budget 5%); only the seed changes
# (edit draw + model init/sampling together), via run_experiments.py --shard D --seed N. Seed 1 is never touched.
# A run that is not `completed` restarts from epoch 0 (no mid-training resume); the earlier attempt's log is kept as
# <run>.attemptN-interrupted.log and is never used as a result. One chain per machine (flock), no other training running.
set -u
cd "$(dirname "$0")/../../../.."
ROOT=$PWD; B=$ROOT/runs/baby_products; mkdir -p "$B/logs"
exec 9>"$B/.chain-D.lock"; flock -n 9 || { echo "another D chain holds the lock"; exit 1; }
if pgrep -f "run_backbone.py|run_experiments.py|run_seed" | grep -vx "$$" >/dev/null; then echo "another training process is running on this machine"; exit 1; fi
source "$ROOT/.venv/bin/activate"
export PYTHONDONTWRITEBYTECODE=1
CHAIN=$B/chain-D.log
echo "$(date -u +%FT%TZ) chain start" >> "$CHAIN"
done_state() { python - "$B/training-status.json" "$1" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); sys.exit(0 if d['runs'].get(sys.argv[2],{}).get('state')=='completed' else 1)
PY
}
for s in 2 3; do
  for model in BPR LightGCN; do
    name=repeat_add-5pct-$model-s$s
    if [ -f "$B/training-status.json" ] && done_state "$name"; then echo "$(date -u +%FT%TZ) SKIP $name already completed" >> "$CHAIN"; continue; fi
    log=$B/logs/$name.log
    if [ -s "$log" ]; then
      n=1; while [ -e "$B/logs/$name.attempt$n-interrupted.log" ]; do n=$((n+1)); done
      mv "$log" "$B/logs/$name.attempt$n-interrupted.log"
      echo "$(date -u +%FT%TZ) kept earlier attempt as $name.attempt$n-interrupted.log; $name restarts from epoch 0" >> "$CHAIN"
    fi
    echo "$(date -u +%FT%TZ) START $name" >> "$CHAIN"
    python -u experiments/baby_products/run_experiments.py --shard D --seed "$s" --backbones "$model" --device cpu >> "$B/queue-D-s$s.log" 2>&1
    if done_state "$name"; then echo "$(date -u +%FT%TZ) COMPLETED $name" >> "$CHAIN"
    else echo "$(date -u +%FT%TZ) FAILED $name (see queue-D-s$s.log); stopping the chain" >> "$CHAIN"; exit 1; fi
  done
done
echo "$(date -u +%FT%TZ) chain finished" >> "$CHAIN"
