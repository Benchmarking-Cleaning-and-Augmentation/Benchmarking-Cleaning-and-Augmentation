#!/usr/bin/env bash
#SBATCH --job-name=llard
#SBATCH --dependency=singleton
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/llard/slurm-%x-know-%j.out

# Phases 5-8 for one dataset: data prep, preference knowledge, embeddings,
# relation knowledge. Every stage is resumable, so resubmitting the same command
# after a crash or a timeout continues where it stopped.
#
# GPUs: up to 2, one vLLM server each. Every job named "llard" carries
# --dependency=singleton, so only one of them runs at a time.
# submit_all.sh instead runs it on 1 GPU with STOP_AFTER_EMBED=1 and does
# Phase 8 as sharded 1-GPU arrays (cot_shard.sbatch, export.sbatch).
#
# Submit from the repository root:
#   mkdir -p logs/llard
#   sbatch llard/scripts/knowledge.sbatch ml1m
#
# Smoke test (separate directory data/<ds>/llard_smoke, first 20 users):
#   LLARD_KDIR=llard_smoke LIMIT=20 sbatch llard/scripts/knowledge.sbatch ml1m
set -euo pipefail

DATASET=$1
source llard/scripts/env.sh   # sbatch runs a copy of this file, so paths are relative to the repo root
source llard/scripts/serve_llm.sh
trap llm_stop EXIT

LIMIT_ARG=()
[[ -n "${LIMIT:-}" ]] && LIMIT_ARG=(--limit "$LIMIT")
KDIR=data/$DATASET/${LLARD_KDIR:-llard}
echo "job=${SLURM_JOB_ID:-local} host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-} dataset=$DATASET kdir=$KDIR limit=${LIMIT:-none}"
nvidia-smi -L || true
stamp() { echo "[$(date '+%F %T')] $*"; }

# Phase 5: LLaRD-format data and text fields (CPU, seconds)
if [[ ! -f $KDIR/items.jsonl ]]; then
    stamp "prepare"
    $PY_REC llard/prepare.py --dataset "$DATASET"
fi

# Phase 6: profiles and keywords
stamp "preference knowledge"
llm_start
$PY_LLM llard/gen_preference.py --dataset "$DATASET" "${LIMIT_ARG[@]}" \
    --stages item_profile user_profile item_keywords user_keywords export
llm_stop

# Phase 7: embeddings, LLM servers down, all GPUs for the embedder
stamp "embeddings"
if [[ ! -f $KDIR/prf_k/usr_emb_np.pkl || $KDIR/prf_k/usr_prf.pkl -nt $KDIR/prf_k/usr_emb_np.pkl ]]; then
    $PY_LLM llard/embed.py --dataset "$DATASET"
fi
if [[ -n "${STOP_AFTER_EMBED:-}" ]]; then
    # submit_all.sh runs Phase 8 as 1-GPU shard arrays (cot_shard.sbatch) instead
    stamp "stopping after embeddings: $KDIR"
    exit 0
fi

# Phase 8: user-centric CoT, stage-wise
stamp "relation knowledge"
llm_start
$PY_LLM llard/gen_relation.py --dataset "$DATASET" "${LIMIT_ARG[@]}" --stages step1 step2 step3 step4
llm_stop
$PY_LLM llard/gen_relation.py --dataset "$DATASET" "${LIMIT_ARG[@]}" --stages export
stamp "done: $KDIR"
