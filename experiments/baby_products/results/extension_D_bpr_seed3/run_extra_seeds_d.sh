#!/usr/bin/env bash
# Baby Products repeat_add extra seeds for ONE backbone, strictly sequential, one training at a time.
# Usage: run_extra_seeds_d.sh MODEL [SEED ...]     (MODEL = BPR | LightGCN; SEEDs default to "2 3")
#   nohup bash experiments/baby_products/run_extra_seeds_d.sh BPR           > /dev/null 2>&1 < /dev/null &   # seeds 2 then 3
#   nohup bash experiments/baby_products/run_extra_seeds_d.sh LightGCN 2    > /dev/null 2>&1 < /dev/null &   # seed 2 only
#   nohup bash experiments/baby_products/run_extra_seeds_d.sh LightGCN 3    > /dev/null 2>&1 < /dev/null &   # seed 3 only
#
# Same frozen code and settings as seed 1 (max 300 epochs, eval_step 5, stopping_step 4, budget 5%, CPU);
# only the seed changes (edit draw + model init/sampling together), via run_experiments.py --shard D --seed N --backbones MODEL.
# Seed 1 is never touched. A run that is not `completed` restarts from epoch 0 (no mid-training resume); the earlier
# attempt's log is kept as <run>.attemptN-interrupted.log and is never used as a result.
# One chain per machine (flock) and no other training running on the machine.
set -u
MODEL=${1:?usage: run_extra_seeds_d.sh BPR|LightGCN [SEED ...]}
shift; SEEDS=${*:-2 3}
for x in $SEEDS; do case "$x" in 2|3) ;; *) echo "seed must be 2 or 3 (seed 1 is the finished main run)"; exit 2;; esac; done
case "$MODEL" in BPR|LightGCN) ;; *) echo "model must be BPR or LightGCN"; exit 2;; esac
cd "$(dirname "$0")/../.."
ROOT=$PWD; B=$ROOT/runs/baby_products; mkdir -p "$B/logs"
exec 9>"$B/.chain-D.lock"; flock -n 9 || { echo "another D chain holds the lock"; exit 1; }
if pgrep -f "run_backbone.py|run_experiments.py|run_seed" | grep -vx "$$" >/dev/null; then echo "another training process is running on this machine"; exit 1; fi
source "$ROOT/.venv/bin/activate"
export PYTHONDONTWRITEBYTECODE=1
if [ "$SEEDS" = "2 3" ]; then CHAIN=$B/chain-D-$MODEL.log; else CHAIN=$B/chain-D-$MODEL-s${SEEDS// /_}.log; fi
echo "$(date -u +%FT%TZ) chain start ($MODEL, seeds: $SEEDS)" >> "$CHAIN"
done_state() { python - "$B/training-status.json" "$1" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); sys.exit(0 if d['runs'].get(sys.argv[2],{}).get('state')=='completed' else 1)
PY
}
for s in $SEEDS; do
  # the edited train for this seed (deterministic from --seed); skipped if it already exists
  [ -f "$B/interventions/repeat_add-s$s/train_edited.csv" ] || python experiments/baby_products/apply_methods.py --seed "$s" --methods repeat_add >> "$B/logs/apply-repeat_add-s$s.log" 2>&1
  name=repeat_add-5pct-$MODEL-s$s
  if [ -f "$B/training-status.json" ] && done_state "$name"; then echo "$(date -u +%FT%TZ) SKIP $name already completed" >> "$CHAIN"; continue; fi
  log=$B/logs/$name.log
  if [ -s "$log" ]; then
    n=1; while [ -e "$B/logs/$name.attempt$n-interrupted.log" ]; do n=$((n+1)); done
    mv "$log" "$B/logs/$name.attempt$n-interrupted.log"
    echo "$(date -u +%FT%TZ) kept earlier attempt as $name.attempt$n-interrupted.log; $name restarts from epoch 0" >> "$CHAIN"
  fi
  echo "$(date -u +%FT%TZ) START $name" >> "$CHAIN"
  python -u experiments/baby_products/run_experiments.py --shard D --seed "$s" --backbones "$MODEL" --device cpu >> "$B/queue-D-$MODEL-s$s.log" 2>&1
  if done_state "$name"; then echo "$(date -u +%FT%TZ) COMPLETED $name" >> "$CHAIN"
  else echo "$(date -u +%FT%TZ) FAILED $name (see queue-D-$MODEL-s$s.log); stopping the chain" >> "$CHAIN"; exit 1; fi
done
echo "$(date -u +%FT%TZ) chain finished ($MODEL, seeds: $SEEDS)" >> "$CHAIN"
