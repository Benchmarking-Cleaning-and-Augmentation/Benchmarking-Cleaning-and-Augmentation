#!/usr/bin/env bash
# Fetch the official LLMRec code at a pinned commit, apply the benchmark patch
# and copy this folder's scripts into the checkout.
#
#   bash llmrec/setup.sh                       # checkout in llmrec/LLMRec
#   LLMREC_DIR=/path/to/LLMRec bash llmrec/setup.sh
#
# Safe to run again: an existing checkout is reused, an applied patch is
# detected and skipped, and the scripts are copied over again.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLMREC_URL="${LLMREC_URL:-https://github.com/HKUDS/LLMRec.git}"
LLMREC_COMMIT="169f361408dedc2334b6aac9ff7a8d016cc84230"
LLMREC_DIR="${LLMREC_DIR:-$HERE/LLMRec}"
PATCH="$HERE/patches/llmrec_benchmark.patch"

# 1. clone
if [[ -d "$LLMREC_DIR/.git" ]]; then
    echo "using existing checkout $LLMREC_DIR"
else
    git clone "$LLMREC_URL" "$LLMREC_DIR"
fi

# 2. pinned commit
if [[ "$(git -C "$LLMREC_DIR" rev-parse HEAD)" != "$LLMREC_COMMIT" ]]; then
    git -C "$LLMREC_DIR" fetch --quiet origin "$LLMREC_COMMIT" 2>/dev/null || true
    git -C "$LLMREC_DIR" checkout --quiet "$LLMREC_COMMIT"
fi
echo "LLMRec at $LLMREC_COMMIT"

# 3. patch
if git -C "$LLMREC_DIR" apply --reverse --check "$PATCH" 2>/dev/null; then
    echo "patch already applied"
elif git -C "$LLMREC_DIR" apply --check "$PATCH"; then
    git -C "$LLMREC_DIR" apply "$PATCH"
    echo "patch applied"
else
    echo "error: $PATCH neither applies nor is already applied in $LLMREC_DIR" >&2
    exit 1
fi

# 4. our scripts (they use paths relative to the checkout root)
mkdir -p "$LLMREC_DIR/data_preprocess" "$LLMREC_DIR/data" "$LLMREC_DIR/results"
cp "$HERE"/data_preprocess/*.py "$LLMREC_DIR/data_preprocess/"
cp "$HERE/eval_topk.py" "$HERE/summarize_seeds.py" "$LLMREC_DIR/"
echo "scripts copied into $LLMREC_DIR"
