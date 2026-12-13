#!/usr/bin/env bash
# Build the LLaRD-style LLM knowledge of one dataset (see llard/README.md).
#
#   bash llard/build_knowledge.sh ml1m
#   LIMIT=50 bash llard/build_knowledge.sh ml1m                  # smoke test, writes data/ml1m/llard_smoke/
#   SKIP_RELATION_STEPS34=1 bash llard/build_knowledge.sh amazon_baby_products
#
# Stages (each one resumes from its own cache, so the script can be rerun after
# an interruption and only the missing work is done):
#   1. prepare.py          LLaRD inputs from data/<dataset>/{train,valid,test}.csv (skipped if items.jsonl exists)
#   2. gen_preference.py   profiles and keywords                        (vLLM server up)
#   3. embed.py            Qwen3-Embedding vectors                      (server down, GPU free)
#   4. gen_relation.py     CoT Steps 1-4 (or 1-2)                       (vLLM server up)
#   5. gen_relation.py     export -> edge_scores.csv                    (no server)
#
# Environment:
#   PYTHON                 python interpreter (default: python)
#   VLLM                   vllm command (default: vllm)
#   LLM_MODEL              generator, a Hugging Face name or local path (default: Qwen/Qwen3.6-35B-A3B-FP8)
#   EMBED_MODEL            embedder (default: Qwen/Qwen3-Embedding-8B)
#   PORT                   port of the local vLLM server (default: 8000)
#   GPU_MEM_UTIL           --gpu-memory-utilization of the server (default: 0.90)
#   VLLM_ARGS              extra arguments appended to `vllm serve` (default: none)
#   READY_TIMEOUT          seconds to wait for the server to come up (default: 3600)
#   LIMIT                  first N users only (--limit N); output goes to data/<dataset>/llard_smoke/
#   SKIP_RELATION_STEPS34  1 = run CoT Steps 1-2 only; edge_scores.csv does not depend on Steps 3-4
#   LLARD_LLM_URLS         if set, use these already running OpenAI-compatible servers
#                          (comma separated, e.g. http://host:8000/v1) and start none.
#                          They must serve the generator under the name "llard-gen".
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -ne 1 ]]; then
    echo "usage: bash llard/build_knowledge.sh <dataset>" >&2
    exit 2
fi
DS=$1
PYTHON=${PYTHON:-python}
VLLM=${VLLM:-vllm}
LLM_MODEL=${LLM_MODEL:-Qwen/Qwen3.6-35B-A3B-FP8}
EMBED_MODEL=${EMBED_MODEL:-Qwen/Qwen3-Embedding-8B}
PORT=${PORT:-8000}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
VLLM_ARGS=${VLLM_ARGS:-}
READY_TIMEOUT=${READY_TIMEOUT:-3600}
SERVED_NAME=llard-gen   # must match SERVED_NAME in llard/common.py

LIMIT_ARGS=()
if [[ -n ${LIMIT:-} ]]; then
    LIMIT_ARGS=(--limit "$LIMIT")
    # A partial run gets its own folder, so a full run never reuses its cache.
    export LLARD_KDIR=${LLARD_KDIR:-llard_smoke}
fi
KDIR=data/$DS/${LLARD_KDIR:-llard}

RELATION_STEPS=(step1 step2 step3 step4)
if [[ ${SKIP_RELATION_STEPS34:-0} == 1 ]]; then
    RELATION_STEPS=(step1 step2)
fi

EXTERNAL=0
if [[ -n ${LLARD_LLM_URLS:-} ]]; then
    EXTERNAL=1
else
    export LLARD_LLM_URLS=http://127.0.0.1:$PORT/v1
fi
URL=http://127.0.0.1:$PORT/v1
SERVER_PID=""

log() { echo "[build_knowledge $(date '+%H:%M:%S')] $*"; }

start_server() {  # start_server <log file>
    [[ $EXTERNAL == 1 ]] && { log "using running servers $LLARD_LLM_URLS"; return; }
    if curl -sf "$URL/models" >/dev/null 2>&1; then
        echo "port $PORT already serves a model; stop it or set PORT" >&2
        exit 1
    fi
    mkdir -p "$(dirname "$1")"
    log "starting vLLM ($LLM_MODEL) on port $PORT, log $1"
    local launcher=()
    # Own process group, so the server and its engine processes stop together.
    command -v setsid >/dev/null 2>&1 && launcher=(setsid)
    # shellcheck disable=SC2086
    ${launcher[@]+"${launcher[@]}"} "$VLLM" serve "$LLM_MODEL" \
        --served-model-name "$SERVED_NAME" --host 127.0.0.1 --port "$PORT" \
        --tensor-parallel-size 1 --max-model-len 32768 --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --enable-prefix-caching --language-model-only --seed 42 $VLLM_ARGS \
        >"$1" 2>&1 &
    SERVER_PID=$!
    local waited=0
    until curl -sf "$URL/models" >/dev/null 2>&1; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            SERVER_PID=""
            echo "vLLM server exited during start-up; see $1" >&2
            exit 1
        fi
        if (( waited >= READY_TIMEOUT )); then
            echo "vLLM server not ready after ${READY_TIMEOUT}s; see $1" >&2
            exit 1
        fi
        sleep 10
        waited=$((waited + 10))
    done
    log "server ready after ${waited}s"
}

stop_server() {
    [[ -z $SERVER_PID ]] && return 0
    log "stopping vLLM server"
    local target=$SERVER_PID
    # With setsid the server leads its own process group: signal the whole group.
    kill -0 -- "-$SERVER_PID" 2>/dev/null && target=-$SERVER_PID
    kill -TERM -- "$target" 2>/dev/null || true
    local waited=0
    while kill -0 -- "$target" 2>/dev/null && (( waited < 60 )); do
        sleep 2
        waited=$((waited + 2))
    done
    kill -KILL -- "$target" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
}

trap stop_server EXIT
trap 'exit 130' INT TERM

# 1. LLaRD-format inputs.
if [[ -f $KDIR/items.jsonl ]]; then
    log "$KDIR/items.jsonl exists, skipping prepare.py"
else
    "$PYTHON" llard/prepare.py --dataset "$DS"
fi

# 2. Preference knowledge.
start_server "$KDIR/logs/vllm_preference.log"
"$PYTHON" llard/gen_preference.py --dataset "$DS" --model_path "$LLM_MODEL" \
    --stages item_profile user_profile item_keywords user_keywords export ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}
stop_server

# 3. Embeddings, redone only when the exported knowledge is newer than the vectors.
PRF=$KDIR/prf_k
if [[ ! -f $PRF/usr_emb_np.pkl || ! -f $PRF/itm_emb_np.pkl \
      || $PRF/usr_prf.pkl -nt $PRF/usr_emb_np.pkl || $PRF/itm_prf.pkl -nt $PRF/itm_emb_np.pkl ]]; then
    if [[ -d $PRF/_embed_shards ]]; then
        # Shards left by an interrupted run are reused, unless the knowledge changed since.
        find "$PRF/_embed_shards" -name 'out_*.npy' \
            \( ! -newer "$PRF/usr_prf.pkl" -o ! -newer "$PRF/itm_prf.pkl" \) -delete
    fi
    "$PYTHON" llard/embed.py --dataset "$DS" --model "$EMBED_MODEL"
else
    log "embeddings are up to date, skipping embed.py"
fi

# 4. Relation knowledge (user-centric CoT).
start_server "$KDIR/logs/vllm_relation.log"
"$PYTHON" llard/gen_relation.py --dataset "$DS" --model_path "$LLM_MODEL" \
    --stages "${RELATION_STEPS[@]}" ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}
stop_server

# 5. Export (no server needed).
"$PYTHON" llard/gen_relation.py --dataset "$DS" --model_path "$LLM_MODEL" \
    --stages export ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}
log "done: $KDIR/edge_scores.csv"
