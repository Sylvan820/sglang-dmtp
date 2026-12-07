# Chunked Prefill and Prefix Reuse

Qwen4 HC/QSA DMTP supports chunked prefill and conservative Radix Cache reuse while retaining spec-v2, overlap scheduling, block verification, and decode CUDA Graphs. The existing full-prefill, no-cache launcher defaults remain unchanged.

## Launch

```bash
TARGET_MODEL=/path/to/Qwen4-35B-A3B \
DRAFT_MODEL=/path/to/Qwen4-35B-A3B-DMTP \
PREFIX_CACHE=1 CHUNKED_PREFILL_SIZE=4096 \
TP_SIZE=4 CONTEXT_LENGTH=65536 MAX_TOTAL_TOKENS=131072 \
bash scripts/dmtp/serve_qwen4_35b.sh
```

Chunks must contain whole KV pages. Prefix reuse requires `extra_buffer` Mamba checkpoints, text-only colocated execution, and unquantized weights. Hierarchical cache, LMCache, and alternative radix backends are not supported by the HC sidecar. Budget additional memory before increasing KV capacity; the example is not a guarantee of fit on every GPU.

Target and DFlash2 reuse cached radix pages. Native MTP rebuilds its request-private prefix KV from a Target HC sidecar in bounded chunks. It does not overwrite shared pages, and the last reconstructed row uses the new successor token. This remains O(prefix) MTP work, not zero recomputation. Intermediate prefill chunks use the next actual prompt token for the shifted MTP input.

## Test Example

With the server running, send an initial request, an identical repeat, and a request with an appended suffix:

```bash
python scripts/dmtp/test_prefix_reuse.py --base-url http://127.0.0.1:39532
```

The script prints client-observed streaming TTFT, end-to-end latency, prompt/output tokens, and cached tokens. It requires a reported cache hit for the repeat and append cases. It never flushes the server cache, so the initial request is not guaranteed to be cold. Prompt length is tokenizer-dependent; use `--repeats` to fit the configured context. Run on an otherwise idle server for timing comparisons. This smoke test does not replace numerical parity or acceptance-length regression tests.

## Reference Measurements

The December 7 isolated implementation used Qwen4-35B-A3B + DMTP on four NVIDIA L20X GPUs, TP4, BF16, spec-v2, overlap, decode CUDA Graphs, block verification, and 4,096-token chunks. Input length was 34,331 tokens. These are the isolated implementation's measurements, not a new benchmark of this public port.

64-token outputs, median of three runs:

| Path | Cached Tokens | TTFT | Decode tok/s |
| :--- | ---: | ---: | ---: |
| Original full prefill, no cache | 0 | 556 ms | 404-423 |
| Chunked, no cache | 0 | 1,188 ms | 325-386 |
| Chunked, cold Radix request | 0 | 1,296 ms | 408-431 |
| Repeated prefix | 34,304 | 197 ms | 384-403 |
| Prefix plus 64 input tokens | 34,304 | 204 ms | 649-653 |

Repeated-prefix TTFT fell 64.6% (2.82x); appending 64 tokens reduced it 63.3% (2.73x) relative to the original full-prefill run. The appended segment had higher acceptance; its decode rate is not a controlled throughput speedup.

1,024-token outputs, one run per path:

| Path | TTFT | End-to-End | Decode tok/s | Acceptance Length, Including Bonus |
| :--- | ---: | ---: | ---: | ---: |
| Original full prefill | 640 ms | 2.768 s | 480.7 | 4.214 |
| Chunked, first cold request | 5,220 ms | 7.539 s | 441.1 | 3.890 |
| Radix hit, 34,304 tokens | 273 ms | 2.442 s | 471.5 | 4.124 |

The long-output cache-hit run reduced TTFT by 57.3% and end-to-end latency by 11.8%. Acceptance length was about 2.1% lower. Cold requests are slower, particularly with first-use shape warmup; cache reuse is the primary benefit, not a general decode speedup.

The HC sidecar adds approximately 2 GiB per GPU at a 131K-token budget in this configuration, excluding Native MTP private pools and GDN checkpoint buffers. Basic isolated checks covered 34.3K chunked input without OOM, branching prefixes, eviction/slot reuse, and two-request mixing. Repeated cold runs showed small BF16 numerical variations. Broader deployment validation is still required.
