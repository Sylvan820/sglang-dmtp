#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
TARGET_MODEL="${TARGET_MODEL:?Set TARGET_MODEL to the matching Qwen3.8-27B directory with native MTP weights}"
DRAFT_MODEL="${DRAFT_MODEL:?Set DRAFT_MODEL to the downloaded Piggy12/Qwen3.8-27B-DMTP directory}"
TP_SIZE="${TP_SIZE:-4}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-32768}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-32}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-262144}"
PORT="${PORT:-39532}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
if (( TP_SIZE < 1 )); then echo "TP_SIZE must be positive" >&2; exit 2; fi
if (( MAX_RUNNING_REQUESTS < 1 || MAX_RUNNING_REQUESTS > 32 )); then echo "MAX_RUNNING_REQUESTS must be in 1..32" >&2; exit 2; fi
if [[ ! -d "$TARGET_MODEL" || ! -f "$TARGET_MODEL/config.json" ]]; then echo "Target model/config not found: $TARGET_MODEL" >&2; exit 2; fi
RUNTIME_DRAFT="$("$PYTHON" "$ROOT/scripts/dmtp/prepare_qwen38_27b.py" "$DRAFT_MODEL")"
mapfile -t GRAPH_BATCHES < <(seq 1 "$MAX_RUNNING_REQUESTS")
export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export SGLANG_DFLASH_PREFILL_REFILL_TARGET=1
if (( CONTEXT_LENGTH > 32768 )); then export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="${SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN:-1}"; fi
export SGLANG_DMTP_T1_RESIDUAL=1 SGLANG_MTP_PREFIX_TARGET_ONLY=0 SGLANG_MTP_PREFIX_HEAD_GRAPH=0
export SGLANG_MTP_PREFIX_HEAD_CONDITIONER_GRAPH="${SGLANG_MTP_PREFIX_HEAD_CONDITIONER_GRAPH:-1}"
export SGLANG_DMTP_FA3_SKIP_DENSE_MASK=1 SGLANG_MTP_PREFIX_MTP_GRAPH=1
export SGLANG_MTP_PREFIX_MTP_GRAPH_IMPL=native_bridge SGLANG_MTP_PREFIX_SKIP_UNUSED_LOGITS=1
export SGLANG_MTP_PREFIX_CONDITIONER_GRAPH=1 SGLANG_MTP_PREFIX_ANCHOR_WINDOW_GRAPH=1
exec "$PYTHON" -m sglang.launch_server --model-path "$TARGET_MODEL" --speculative-draft-model-path "$RUNTIME_DRAFT" --tp-size "$TP_SIZE" --dtype bfloat16 --page-size 1 --max-running-requests "$MAX_RUNNING_REQUESTS" --context-length "$CONTEXT_LENGTH" --max-total-tokens "$MAX_TOTAL_TOKENS" --chunked-prefill-size 2048 --mem-fraction-static "${MEM_FRACTION_STATIC:-0.65}" --attention-backend fa3 --speculative-draft-attention-backend fa3 --mamba-radix-cache-strategy extra_buffer --random-seed 42 --speculative-algorithm DFLASH --speculative-num-draft-tokens 8 --speculative-dflash-block-size 8 --cuda-graph-backend-decode full --cuda-graph-bs-decode "${GRAPH_BATCHES[@]}" --cuda-graph-backend-prefill disabled --skip-server-warmup --stream-interval 32 --incremental-streaming-output --host "${HOST:-127.0.0.1}" --port "$PORT"
