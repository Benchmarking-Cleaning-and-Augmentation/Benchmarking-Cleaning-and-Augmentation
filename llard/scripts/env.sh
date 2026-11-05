# Sourced by every LLaRD script. Paths and the runtime settings the vLLM stack
# needs on this server (the same ones Esther's LLMRec jobs use).

LLARD_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export LLARD_ROOT
ENVS=${LLARD_ENVS:-/home/bonwoo/DS535_RecSys/bonwoo/envs}
export PY_LLM=$ENVS/llm/bin/python      # vLLM 0.32.0, torch 2.13 cu129 (knowledge generation)
export PY_REC=$ENVS/rec/bin/python      # RecBole 1.2.1, torch 2.8 cu128, faiss, numba (training)

# Models are read from the existing HF cache (Qwen3.6-35B-A3B-FP8 was already
# downloaded there by Esther; Qwen3-Embedding-8B was added). Never download
# inside a job.
export HF_HOME=${HF_HOME:-/home/bonwoo/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# DeepGEMM JIT needs nvcc >= 12.9 (server has 12.8); FlashInfer's sampler JIT
# needs nvcc + ninja. Same workarounds as esther/LLMRec/data_preprocess/llm_augment.sbatch.
export VLLM_USE_DEEP_GEMM=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$ENVS/llm/bin:$CUDA_HOME/bin:$PATH
export PYTHONUNBUFFERED=1

cd "$LLARD_ROOT"
