#!/usr/bin/env bash
# Start or stop one OpenAI-compatible vLLM server per allocated GPU.
#
#   source llard/scripts/serve_llm.sh
#   llm_start            # sets LLARD_LLM_URLS, waits until every server answers
#   ...                  # run the generation stages
#   llm_stop
#
# Qwen3.6-35B-A3B-FP8 fits on one H100, so the servers are data parallel
# (TP=1) and the client shards requests by entity_id % n_servers.

LLM_MODEL=${LLM_MODEL:-Qwen/Qwen3.6-35B-A3B-FP8}
LLM_MAX_LEN=${LLM_MAX_LEN:-32768}
LLM_GPU_UTIL=${LLM_GPU_UTIL:-0.90}
LLM_PIDS=()

# Wait until a GPU has the memory vLLM will ask for. Processes of the previous
# stage (servers, embedding workers) can take a while to release theirs, and a
# server started too early dies with "Free memory on device ... is less than
# desired GPU memory utilization".
wait_gpu_free() {
    local gpu=$1
    for _ in $(seq 1 60); do
        CUDA_VISIBLE_DEVICES=$gpu "$PY_LLM" -c "
import sys, torch
free, total = torch.cuda.mem_get_info(0)
sys.exit(0 if free >= ($LLM_GPU_UTIL + 0.02) * total else 1)" 2> /dev/null && return 0
        sleep 10
    done
    echo "GPU $gpu still busy after 10 min"
    return 1
}

llm_start() {
    local logdir=${1:-$LLARD_ROOT/logs/llard}
    mkdir -p "$logdir"
    IFS=',' read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:-0}"
    gpus=("${gpus[@]:0:2}")   # LLaRD never uses more than 2 GPUs (account cap 4, shared with LLMRec)
    for g in "${gpus[@]}"; do wait_gpu_free "$g" || return 1; done
    # Ports derived from the job id so two jobs on the shared node never collide.
    local base=$(( 20000 + (${SLURM_JOB_ID:-$$} % 2000) * 8 ))
    local urls=()
    for k in "${!gpus[@]}"; do
        local port=$(( base + k ))
        CUDA_VISIBLE_DEVICES=${gpus[$k]} vllm serve "$LLM_MODEL" \
            --served-model-name llard-gen \
            --host 127.0.0.1 --port "$port" \
            --tensor-parallel-size 1 \
            --max-model-len "$LLM_MAX_LEN" \
            --gpu-memory-utilization "$LLM_GPU_UTIL" \
            --enable-prefix-caching \
            --language-model-only \
            --seed 42 \
            > "$logdir/vllm_${SLURM_JOB_ID:-local}_gpu${gpus[$k]}.log" 2>&1 &
        LLM_PIDS+=($!)
        urls+=("http://127.0.0.1:$port/v1")
    done
    export LLARD_LLM_URLS=$(IFS=,; echo "${urls[*]}")
    echo "waiting for ${#urls[@]} vLLM server(s): $LLARD_LLM_URLS"
    for url in "${urls[@]}"; do
        for _ in $(seq 1 180); do
            curl -sf "$url/models" > /dev/null && break
            for pid in "${LLM_PIDS[@]}"; do
                kill -0 "$pid" 2> /dev/null || { echo "a vLLM server died, see $logdir"; return 1; }
            done
            sleep 10
        done
        curl -sf "$url/models" > /dev/null || { echo "server $url not ready after 30 min"; return 1; }
    done
    echo "vLLM ready"
}

llm_stop() {
    for pid in "${LLM_PIDS[@]}"; do
        kill "$pid" 2> /dev/null
    done
    for pid in "${LLM_PIDS[@]}"; do
        wait "$pid" 2> /dev/null
    done
    LLM_PIDS=()
    echo "vLLM stopped"
}
