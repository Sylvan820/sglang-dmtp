# Chunked Prefill and Prefix Reuse

Qwen4 HC/QSA DMTP supports chunked prefill and conservative Radix Cache reuse while retaining spec-v2, overlap scheduling, block verification, and decode CUDA Graphs. The Qwen4 launcher enables 4,096-token chunks, Radix Cache, and Target Breakable Prefill graphs by default. Native MTP prefill stays eager and uses KV-only when eligible.

## Launch

```bash
TARGET_MODEL=/path/to/Qwen4-35B-A3B \
DRAFT_MODEL=/path/to/Qwen4-35B-A3B-DMTP \
PREFIX_CACHE=1 CHUNKED_PREFILL_SIZE=4096 TARGET_PREFILL_GRAPH=breakable \
TP_SIZE=4 CONTEXT_LENGTH=65536 MAX_TOTAL_TOKENS=131072 \
bash scripts/dmtp/serve_qwen4_35b.sh
```

Chunks must contain whole KV pages. Prefix reuse requires `extra_buffer` Mamba checkpoints, text-only colocated execution, and unquantized weights. Hierarchical cache, LMCache, and alternative radix backends are not supported by the HC sidecar. Budget additional memory before increasing KV capacity; the example is not a guarantee of fit on every GPU.

Target and DFlash2 reuse cached radix pages. Native MTP rebuilds its request-private prefix KV from a Target HC sidecar in bounded chunks. It does not overwrite shared pages, and the last reconstructed row uses the new successor token. This remains O(prefix) MTP work, not zero recomputation. Intermediate prefill chunks use the next actual prompt token for the shifted MTP input.

The Target captures the 4,096-token prefill bucket. Native MTP prefill never captures a graph: for a supported single-layer QSA MTP, intermediate chunks and prefix-rebuild chunks only compute the trained input fusion, HC read, full-shaped projections, RoPE, KV writes, and compressed-index/ring updates. They skip attention queries, output projection, and MoE work whose output has no consumer. Final chunks and batches containing a final request retain the complete eager forward. Unsupported layouts fall back to the full path.

Parity checks are opt-in. Set `SGLANG_DMTP_QSA_PARITY_CHECK=1` to check the first batch/row/prefix shape against eager state writes; `SGLANG_DMTP_QSA_CHECK_ALL=1` or `SGLANG_DMTP_QSA_RECHECK_ALL=1` forces repeated checks. By default no parity snapshots or reference forwards run, including on first requests, and async commit does not wait for a parity warmup. Diagnostics add overhead and should not be enabled for timing. Native decode/MTP graphs remain enabled independently of Native prefill. FP8 snapshots use aliasing byte views, preserving all encodings and non-contiguous storage without numeric conversion.

To compare with the old full-prefill recipe, launch a separate idle server with `PREFIX_CACHE=0 CHUNKED_PREFILL_SIZE=-1 TARGET_PREFILL_GRAPH=disabled`. Keep model, input, sampling, and output budget identical. Increasing a prefill bucket or context capacity requires separate memory and correctness validation.

## Test Example

With the server running, send an initial request, an identical repeat, and a request with an appended suffix:

```bash
python scripts/dmtp/test_prefix_reuse.py --base-url http://127.0.0.1:39532
```

The script prints client-observed streaming TTFT, end-to-end latency, prompt/output tokens, and cached tokens. It requires a reported cache hit for the repeat and append cases. It never flushes the server cache, so the initial request is not guaranteed to be cold. Prompt length is tokenizer-dependent; use `--repeats` to fit the configured context. Run on an otherwise idle server for timing comparisons. This smoke test does not replace numerical parity or acceptance-length regression tests.

For the whole-prompt/no-Radix reference, restart the idle test server with the same models, capacity, and concurrency plus `PREFIX_CACHE=0 CHUNKED_PREFILL_SIZE=-1 TARGET_PREFILL_GRAPH=disabled`, then run:

```bash
python scripts/dmtp/test_prefix_reuse.py --base-url http://127.0.0.1:39532 --allow-no-cache
```

Keep `--repeats` and `--output-tokens` identical across runs. Use `CHUNKED_PREFILL_SIZE=4096 PREFIX_CACHE=0 TARGET_PREFILL_GRAPH=disabled` for a chunk-only ablation. This separates the original whole-prompt recipe, chunking alone, and the optimized cached pipeline; it does not treat their combined gains as a pure cache-only speedup.

## Reference Measurements

### December 9: B1 Static Planning and T1 Reads

The DMTP FlashInfer SWA graph path now uses exact host lengths and reusable B1 CSR buffers. Draft and Target verification widths remain distinct (8 versus 9 for the measured checkpoint). Both SWA and full-attention wrappers still refresh the underlying C++ plan each step; only immutable host layouts are cached. Missing exact CPU lengths, compact caches, masks, unsupported backends, and larger batches retain the original planner.

Greedy B1 continuation can reuse shape-static T1 read storage after request ownership has been checked. New requests and prefill invalidate the shortcut. Explicit parity/recheck flags retain strict state validation. Defaults are `SGLANG_DMTP_QSA_FAST_DFLASH_PLAN=1`, `SGLANG_DMTP_QSA_STATIC_DFLASH_ARGS=1`, and `SGLANG_DMTP_QSA_FAST_T1=1`; set each to `0` for its ablation. Deferred T1 preparation remains experimental and **off** (`SGLANG_DMTP_QSA_DEFER_T1=0`).

The isolated Qwen4-35B-A3B report measured four L20X GPUs, TP4/BF16, greedy B1, 2,051 prompt tokens, and 256 generated tokens. Repeated prompts reused 2,048 tokens. Each process had two warmup pairs followed by five measured cold/hit pairs:

| Recipe | Cold TTFT | Cache-Hit TTFT | Cold Decode ms/step | Cache-Hit Decode ms/step |
| :--- | ---: | ---: | ---: | ---: |
| Previous pipeline | 84.758 ms | 130.357 ms | 8.4970 | 8.5101 |
| Final static CSR + small prefill buckets + Triton GDN graph | 82.560 ms | 45.935 ms | 7.9878 | 7.9979 |
| Same final recipe, static CSR off | 80.290 ms | 42.826 ms | 8.1170 | 8.1161 |

Decode step time fell about 6%; the adjacent CSR ablation saved about 0.12-0.13 ms/step. The 64.8% cache-hit TTFT reduction also requires the small Target prefill buckets and Triton GDN graph configuration below, not just the planner changes. These are sequential-process reference measurements, not a guarantee of identical text or a universal throughput gain. The separate pure-DFlash2 reference was about 8.10 ms/step, with different draft architecture and acceptance trajectories.

The source report passed CPU tests in both parity modes, TP4 strict 2,051/4,099-token cold/hit serving, and per-rank live CSR comparisons. These GPU results belong to the isolated implementation; the public port has its own CPU regression checks.

For the B1 short-prefix configuration, keep the general launcher defaults unchanged and use an explicit override:

```bash
TARGET_MODEL=/path/to/Qwen4-35B-A3B \
DRAFT_MODEL=/path/to/Qwen4-35B-A3B-DMTP \
TP_SIZE=4 MAX_RUNNING_REQUESTS=1 \
SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND=1 \
bash scripts/dmtp/serve_qwen4_35b.sh \
  --cuda-graph-bs-prefill 4 16 32 4096 \
  --linear-attn-prefill-backend triton

python scripts/dmtp/test_prefix_reuse.py \
  --base-url http://127.0.0.1:39532 --output-tokens 256
```

All four prefill buckets are needed to preserve GDN chunk-size compatibility; `[4, 4096]` alone is not equivalent. The smoke script uses tokenizer-dependent prompts and does not reproduce the exact reference input. Set `SGLANG_DMTP_QSA_PARITY_CHECK=1` when starting a separate correctness run, not a timing run. Native MTP prefill remains eager/KV-only.

### December 8: FP8 Snapshots and Opt-In Parity

Pool snapshots, restore, and strict assertions now access one-byte floating tensors through aliasing `uint8` views. This preserves all FP8 bit patterns and non-contiguous storage without numerical conversion. First-shape parity checks are disabled by default; enable `SGLANG_DMTP_QSA_PARITY_CHECK=1` for diagnosis, or `CHECK_ALL` / `RECHECK_ALL` for repeated checks. Normal asynchronous commit no longer waits for a parity pass when diagnostics are disabled.

The isolated source report verified CPU tests in both parity modes, CUDA FP8 tests covering all 256 encodings, and three TP1 FP8-indexer serving smokes (parity on, guarded off, and unset default), each with nine requests. Repeat/append reused 8,192 tokens, and the off/default paths made no parity-only calls. These are correctness checks, not new latency benchmarks or full downstream quality evaluation; they do not establish B32 GPU or all-model validation.

### Target Prefill Graph and Native KV-only

Qwen4-35B-A3B + DMTP, four NVIDIA L20X GPUs, TP4/BF16, 124,667 input tokens, 64 output tokens, Radix + 4,096-token chunks. These are isolated implementation measurements from December 7, not new GPU measurements of this public port.

| Optimization | Before | After | Measurement |
| :--- | ---: | ---: | :--- |
| Target Breakable Prefill graph | 4,321 ms | 2,843 ms | Cold TTFT, median of 3 after 2 warmups; 34.2% lower |
| Native KV-only | 213.58 ms | 99.60 ms | Profiled Native MTP cold-prefill time |
| Native KV-only | 205.51 ms | 96.18 ms | Profiled Native MTP prefix reconstruction; 2.14x faster |
| Native KV-only | 364.63 ms | 286.00 ms | Cache-hit TTFT, median of 5 after 2 warmups; 21.6% lower |
| Native KV-only | 2,809.54 ms | 2,764.13 ms | Cold TTFT, median of 5; 1.6% lower |

The graph comparison did not use KV-only; the KV-only comparison kept Target Prefill graphs enabled on both sides. These are separate ablations, not a single multiplicative end-to-end speedup. A matching 124.7K whole-prompt/no-Radix measurement for the final KV-only recipe is not available in this report.

### Whole-Prompt/No-Radix Multi-Turn Comparison

The same 16 multi-turn agent requests were run with a 128K input / 64K output limit and natural EOS. This comparison predates KV-only:

| Requests | Whole Prompt, No Radix | Chunk4096 + Radix | Chunk4096 + Radix + Target Graph |
| :--- | ---: | ---: | ---: |
| Four initial turns, average TTFT | 770 ms | 1,567 ms | 1,002 ms |
| Twelve subsequent turns, average TTFT | 1,240 ms | 709 ms | 527 ms |
| All sixteen requests, average TTFT | Not reported | 924 ms | 645 ms |

Subsequent-turn TTFT was 57.5% lower than the whole-prompt/no-Radix baseline; cold initial turns remained slower. Do not add the separate KV-only improvement to these measurements as if the combined agent workload had been measured.

KV-only matched complete eager persistent state byte-for-byte in 748 rank-level comparisons, covering full KV, compressed keys, and live ring state. Unowned ring dump rows are excluded from the ring comparison; full KV and compressed rows remain strict. This is a state-write equivalence check, not proof of identical end-to-end text or downstream task scores. Small BF16/MoE routing differences can change long generations.

Target Prefill graph capture took about 10 seconds at startup and added about 1.51 GB per GPU in the measured configuration. HC sidecar memory was approximately 2 GiB/GPU at 131K token capacity, or 4 GiB/GPU at 262K, excluding Native private KV and GDN checkpoints. Native MTP prefill graph capture is disabled. Only Qwen4-35B-A3B TP4 text-only colocated execution was measured; 120B, multimodal serving, PD separation, and production-scale preemption remain unvalidated.

### Earlier Chunked/Radix Baseline

The earlier isolated implementation used the same model/hardware, spec-v2, overlap, decode CUDA Graphs, block verification, and 4,096-token chunks, but no Target Prefill graph or Native KV-only. Input length was 34,331 tokens.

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
