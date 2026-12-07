#!/usr/bin/env bash
set -euo pipefail

: "${TARGET_MODEL:?Set TARGET_MODEL to the matching Qwen4 target directory}"
: "${DRAFT_MODEL:?Set DRAFT_MODEL to the DMTP draft directory}"
PYTHON="${PYTHON:-python}"
TP_SIZE="${TP_SIZE:-4}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-32}"
PREFIX_CACHE="${PREFIX_CACHE:-1}"
CACHE_ARGS=(--mamba-radix-cache-strategy no_buffer --disable-radix-cache)
if [[ "$PREFIX_CACHE" == 1 ]]; then
    CACHE_ARGS=(--mamba-radix-cache-strategy extra_buffer)
elif [[ "$PREFIX_CACHE" != 0 ]]; then
    printf 'PREFIX_CACHE must be 0 or 1\n' >&2
    exit 1
fi
VERIFY_SLOTS="$($PYTHON -c 'import json,sys; c=json.load(open(sys.argv[1])); d=c.get("dflash_config",{}); print(int(d.get("total_proposal_token_count",8)))' "$DRAFT_MODEL/config.json")"
if [[ "$VERIFY_SLOTS" != 8 && "$VERIFY_SLOTS" != 9 ]]; then
    printf 'Unsupported DMTP verification width: %s\n' "$VERIFY_SLOTS" >&2
    exit 1
fi

export SGLANG_DMTP_QSA_OVERLAP=1
export SGLANG_DMTP_QSA_MTP_GRAPH=1
export SGLANG_DMTP_QSA_TWO_DRAFT_GRAPHS=1
export SGLANG_DMTP_QSA_BATCHED_STATE=1
export SGLANG_DMTP_QSA_FUSED_PREPARE=1
export SGLANG_DMTP_QSA_DIRECT_PACK=1
export SGLANG_DMTP_QSA_GPU_COMMIT=1
export SGLANG_DMTP_QSA_FUSED_STATE_READ=1
GRAPH_BATCHES=()
for ((i=1; i<=MAX_RUNNING_REQUESTS; i++)); do GRAPH_BATCHES+=("$i"); done

exec "$PYTHON" -m sglang.launch_server \
    --model-path "$TARGET_MODEL" \
    --trust-remote-code --language-model-only \
    --tp-size "$TP_SIZE" --dtype bfloat16 \
    --attention-backend flashinfer \
    --speculative-draft-attention-backend flashinfer \
    --linear-attn-verify-backend triton --moe-runner-backend triton \
    --page-size 64 \
    --max-running-requests "$MAX_RUNNING_REQUESTS" \
    --context-length "${CONTEXT_LENGTH:-8192}" \
    --max-total-tokens "${MAX_TOTAL_TOKENS:-65536}" \
    --mem-fraction-static "${MEM_FRACTION_STATIC:-0.90}" \
    "${CACHE_ARGS[@]}" \
    --chunked-prefill-size "${CHUNKED_PREFILL_SIZE:-4096}" \
    --cuda-graph-backend-decode full \
    --cuda-graph-backend-prefill "${TARGET_PREFILL_GRAPH:-breakable}" \
    --cuda-graph-bs-prefill "${PREFILL_GRAPH_TOKENS:-4096}" \
    --cuda-graph-bs-decode "${GRAPH_BATCHES[@]}" \
    --disable-cuda-graph-padding \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path "$DRAFT_MODEL" \
    --speculative-draft-model-quantization unquant \
    --speculative-num-draft-tokens "$VERIFY_SLOTS" \
    --speculative-dflash-block-size "$VERIFY_SLOTS" \
    --speculative-use-block-verification \
    --host "${HOST:-127.0.0.1}" --port "${PORT:-39532}" "$@"
