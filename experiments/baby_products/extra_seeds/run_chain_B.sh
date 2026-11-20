#!/usr/bin/env bash
# Baby Products random_drop x BPR, LightGCN with model seeds 2 and 3 (frozen seed-1 edit), strictly sequential.
# Uses experiments/kuairand_pure/extension_B/run_baby_seed.py unchanged. Same environment as the seed-1 run:
# default allocator (no jemalloc), torch 2.15.0+cpu from .venv-pure.
# Resumable: a model run whose manifest says extension_state=completed is skipped; an unfinished run is moved
# aside (not deleted) and restarts from epoch 0 because there is no mid-training resume.
# One chain per machine (flock). Stops at the first failure. Usage: run_chain_B.sh
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD; BASE=$ROOT/runs/baby_products; RT=$BASE/extension_B; RES=$ROOT/experiments/baby_products/results/extension_B
PY=$ROOT/.venv-pure/bin/python
mkdir -p "$BASE" "$RES"
exec 9>"$BASE/.chain-B.lock"; flock -n 9 || { echo "another B chain holds the lock"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
unset LD_PRELOAD MALLOC_CONF
LOG=$BASE/chain-B.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
completed() { "$PY" -I - "$1" <<'PY'
import json,sys
try: sys.exit(0 if json.load(open(sys.argv[1])).get('extension_state')=='completed' else 1)
except Exception: sys.exit(1)
PY
}
log "chain start"
for s in 2 3; do
  all=1
  for m in BPR LightGCN; do
    name=random_drop-5pct-$m-s$s; run=$RT/$name
    if completed "$run/manifest.json"; then continue; fi
    all=0
    if [ -d "$run" ] && [ -n "$(ls -A "$run" 2>/dev/null)" ] && [ -e "$run/recbole_ckpt" -o -e "$run/topk.csv" ]; then
      aside="$run.interrupted-$(date -u +%Y%m%dT%H%M%SZ)"; mv "$run" "$aside"; log "MOVED aside unfinished run: $aside"
      [ -s "$RES/$name.log.txt" ] && echo "=== RESTART $(date -u '+%F %T') UTC: earlier attempt did not complete; training restarts from epoch 0 ===" >> "$RES/$name.log.txt"
    fi
  done
  if [ "$all" = 1 ]; then log "SKIP seed $s (BPR and LightGCN already completed)"; continue; fi
  log "START seed $s"
  "$PY" -u experiments/kuairand_pure/extension_B/run_baby_seed.py --seed "$s" --device cpu >> "$BASE/queue-B-s$s.log" 2>&1 || { log "FAILED seed $s"; exit 1; }
  log "COMPLETED seed $s"
done
log "chain finished"
