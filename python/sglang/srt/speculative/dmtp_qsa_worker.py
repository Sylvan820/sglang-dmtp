"""HC/QSA implementation behind the same DMTP entry as the dense FA3 path."""

import logging
import os
from copy import deepcopy
from dataclasses import dataclass

import torch

from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
from sglang.srt.runtime_context import get_context, get_exec, get_parallel, get_schedule
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.dmtp_qsa_contract import committed_inputs, shifted_prompt
from sglang.srt.speculative.dmtp_qsa_native import NativeQSAMTP, scoped_config

logger = logging.getLogger(__name__)


def validate_recipe(cfg, profile):
    if profile is None or profile.compress_ratio != 4:
        raise ValueError("DMTP HC requires the native ratio-four QSA profile")
    if cfg("speculative_num_draft_tokens") not in (8, 9):
        raise ValueError(
            "DMTP HC supports seven or eight proposals (eight or nine Target slots)"
        )
    if cfg("page_size") < 64 or cfg("page_size") % profile.compress_ratio:
        raise ValueError(
            "DMTP QSA requires native paged KV, not the dense FA3 page-one pool"
        )
    for key in (
        "enable_lora",
        "enable_two_batch_overlap",
        "enable_unified_memory",
        "enable_dp_attention",
    ):
        if cfg(key):
            raise ValueError(f"DMTP QSA has not validated {key}")
    if (
        not cfg("disable_radix_cache")
        and cfg("mamba_radix_cache_strategy") != "extra_buffer"
    ):
        raise ValueError(
            "DMTP QSA prefix reuse requires Mamba extra_buffer checkpoints"
        )
    if not cfg("disable_radix_cache"):
        if not cfg("language_model_only"):
            raise ValueError(
                "DMTP QSA HC prefix reconstruction currently supports text only"
            )
        for key in (
            "enable_hierarchical_cache",
            "enable_lmcache",
            "radix_cache_backend",
        ):
            if cfg(key):
                raise ValueError(f"DMTP QSA HC sidecar does not support {key}")
        if cfg("disaggregation_mode") != "null":
            raise ValueError("DMTP QSA HC sidecar requires colocated execution")
    if not cfg("disable_overlap_schedule"):
        required = (
            "OVERLAP",
            "MTP_GRAPH",
            "TWO_DRAFT_GRAPHS",
            "BATCHED_STATE",
            "FUSED_PREPARE",
            "DIRECT_PACK",
            "GPU_COMMIT",
            "FUSED_STATE_READ",
        )
        if any(os.getenv("SGLANG_DMTP_QSA_" + flag, "0") != "1" for flag in required):
            raise ValueError(
                "DMTP QSA overlap requires the GPU-owned two-graph state path"
            )
        if os.getenv("SGLANG_DMTP_QSA_CACHED_BATCH", "0") == "1":
            raise ValueError("DMTP QSA overlap cannot cache mutable forward batches")
    if cfg("quantization") is not None:
        raise ValueError("DMTP QSA requires unquantized weights")
    chunk_size = cfg("chunked_prefill_size")
    if chunk_size != -1 and (
        chunk_size is None
        or chunk_size < cfg("page_size")
        or chunk_size % cfg("page_size")
    ):
        raise ValueError("DMTP QSA prefill chunks must be whole KV pages")
    if cfg("speculative_draft_window_size") is not None:
        raise ValueError("DMTP QSA compact draft indices are not validated")
    capacity = cfg("max_running_requests")
    if capacity is None or not 1 <= capacity <= 32:
        raise ValueError("DMTP QSA requires explicit capacity 1..32")


@dataclass
class PrefixState:
    request: object
    length: int
    anchor: int
    head: torch.Tensor
    prepared: tuple = None
    sampling: tuple = None


class QSAController:
    uses_hc = True
    draft_slots = 8

    def __init__(self, worker):
        self.worker = worker
        contract = getattr(worker.draft_model, "dmtp_contract", None) or {}
        self.draft_slots = int(contract.get("block_size", 8))
        self.tail_slots = int(
            contract.get("tail_slots", max(6, int(worker.block_size) - 2))
        )
        self.verify_slots = int(contract.get("verify_slots", int(worker.block_size)))
        self.two_graphs = os.getenv("SGLANG_DMTP_QSA_TWO_DRAFT_GRAPHS", "0") == "1"
        self.head = worker.model_runner.model.lm_head
        self.native = NativeQSAMTP(worker)
        self.states = {}
        # Request-owned continuation, not a reusable radix prefix. A slot is
        # replaced only by a zero-prefix first chunk or its exact next chunk.
        self.prefill_continuations = {}
        self.target_hc_cache = None
        self.prepared_embeds = None
        self.graph_used = {}
        self.checked_target = set()
        self.batched_state = (
            self.two_graphs and os.getenv("SGLANG_DMTP_QSA_BATCHED_STATE", "0") == "1"
        )
        self.state_bank = None
        self.direct_pack = os.getenv("SGLANG_DMTP_QSA_DIRECT_PACK", "0") == "1"
        self.gpu_commit = os.getenv("SGLANG_DMTP_QSA_GPU_COMMIT", "0") == "1"
        self.gpu_request_state = (
            self.gpu_commit
            or os.getenv("SGLANG_DMTP_QSA_GPU_REQUEST_STATE", "0") == "1"
        )
        self.fused_state_read = (
            os.getenv("SGLANG_DMTP_QSA_FUSED_STATE_READ", "0") == "1"
        )
        self.reuse_slot_ids = os.getenv("SGLANG_DMTP_QSA_REUSE_SLOT_IDS", "0") == "1"
        self._commit_stream = None
        self._commit_ready_event = None
        self._commit_done_event = None
        self._commit_pending = False
        # B1 A/B did not show an end-to-end win from the extra early graph
        # staging. Keep the safe deferred implementation available for tuning.
        self.defer_t1 = (
            os.getenv("SGLANG_DMTP_QSA_DEFER_T1", "0") == "1"
            and self.two_graphs
            and self.fused_state_read
            and self.gpu_commit
        )
        self._commit_inputs_done_event = None
        self._fast_t1_request = None
        if self.fused_state_read and not self.gpu_commit:
            raise ValueError("Fused T1 reads require GPU commit state")
        if self.gpu_commit and not self.direct_pack:
            raise ValueError("GPU QSA commit requires direct packed graph inputs")
        if self.gpu_request_state and not self.batched_state:
            raise ValueError(
                "GPU QSA request checks require the owned batched state bank"
            )
        if self.direct_pack and (
            not self.batched_state
            or os.getenv("SGLANG_DMTP_QSA_FUSED_PREPARE", "0") != "1"
        ):
            raise ValueError(
                "Direct QSA packing requires batched state and fused graph preparation"
            )

    def init_graphs(self):
        if self.two_graphs:
            if (
                self.native.graph is None
                or self.worker._draft_sampler is not self.df_tail
            ):
                raise RuntimeError("DMTP two-graph mode requires MTP and DF capture")
            return
        from sglang.srt.speculative.dmtp_head_conditioner_graph import (
            SampledHeadConditionerGraphs,
        )
        from sglang.srt.speculative.dmtp_selector_graph import DMTPSelectorGraphs
        from sglang.srt.speculative.mtp_conditioner_graph import ConditionerGraphs

        self.conditioner_graphs = ConditionerGraphs(
            self.worker.draft_model.mtp_prefix_conditioner,
            self.worker.server_args.max_running_requests,
            owner=self,
        )
        self.t1_combined = SampledHeadConditionerGraphs(self, enable_graph=True)
        self.tail_selector = DMTPSelectorGraphs(self, t1=False, enable_graph=True)

    def _hc(self, hc, rows):
        target = self.worker.model_runner.model.model
        if hc is None or hc.shape != (rows, target.hc_count * target.hidden_size):
            raise ValueError("MTP requires HC bundle rows, not DFlash layer means")
        return hc

    def wait_commit(self):
        if getattr(self, "_commit_pending", False):
            torch.cuda.current_stream().wait_event(self._commit_done_event)
            self._commit_pending = False

    def wait_commit_inputs(self):
        # The next block preparation overwrites locations borrowed by pack.
        # Only wait for those reads, not the Native transformer/head/selector.
        if self._commit_pending and self._commit_inputs_done_event is not None:
            torch.cuda.current_stream().wait_event(self._commit_inputs_done_event)

    def _fast_t1_enabled(self):
        return (
            self.two_graphs
            and self.fused_state_read
            and self.gpu_request_state
            and os.getenv("SGLANG_DMTP_QSA_FAST_T1", "1") == "1"
            and not any(
                os.getenv("SGLANG_DMTP_QSA_" + name) == "1"
                for name in ("PARITY_CHECK", "CHECK_ALL", "RECHECK_ALL")
            )
        )

    def _restore_native_prefix(self, batch, index, prefix, next_token):
        if self.target_hc_cache is None or self.native.private_mapping is None:
            raise ValueError("QSA prefix reconstruction needs HC and private native KV")
        slot = int(batch.req_pool_indices[index])
        mapping = self.worker.model_runner.req_to_token_pool.req_to_token
        size = get_schedule().chunked_prefill_size
        size = min(size, 4096) if size and size > 0 else 4096
        chunks = 0
        for start, tokens, hidden, locations in self.target_hc_cache.prefix_parts(
            mapping, slot, prefix, next_token, size
        ):
            self.native.forward(
                tokens=tokens,
                hc=hidden,
                req_indices=batch.req_pool_indices[index : index + 1],
                locations=locations,
                prefixes=[start],
                lengths=[tokens.numel()],
                decode=False,
                need_head=False,
            )
            chunks += 1
        self.states.pop(slot, None)
        self.prefill_continuations.pop(slot, None)
        logger.info(
            "DMTP_QSA_PREFIX_REBUILD slot=%d tokens=%d chunks=%d target_recomputed=0",
            slot,
            prefix,
            chunks,
        )

    def prefill(self, batch, anchors, hc):
        from sglang.srt.speculative.eagle_utils import _eagle_prefill_tail_tokens

        self.wait_commit()
        self._fast_t1_request = None
        lengths = [int(n) for n in batch.extend_lens]
        prefixes = [int(n) for n in batch.prefix_lens]
        slots = batch.req_pool_indices.tolist()
        if len(lengths) != len(prefixes) or len(slots) != len(lengths):
            raise ValueError("DMTP QSA prefill request metadata is misaligned")
        if any(n < 1 for n in lengths) or any(
            p < 0 or p % self.native.profile.compress_ratio for p in prefixes
        ):
            raise ValueError("DMTP QSA continuation must start at a QSA group boundary")
        start = 0
        for i, (slot, prefix, length) in enumerate(zip(slots, prefixes, lengths)):
            previous = self.prefill_continuations.get(slot)
            if prefix:
                if previous is not None and previous[0] is batch.reqs[i]:
                    if previous[1] != prefix:
                        raise ValueError("DMTP QSA continuation length changed")
                    torch._assert_async(
                        batch.input_ids[start] == previous[2],
                        "DMTP QSA continuation does not match the saved lookahead token",
                    )
                elif getattr(self, "target_hc_cache", None) is not None:
                    self._restore_native_prefix(
                        batch, i, prefix, batch.input_ids[start]
                    )
                else:
                    raise ValueError(
                        "DMTP QSA continuation has no matching request state"
                    )
            else:
                self.prefill_continuations.pop(slot, None)
                self.states.pop(slot, None)
            start += length
        hc = self._hc(hc, sum(lengths))
        cache = getattr(self, "target_hc_cache", None)
        if cache is not None:
            cache.store_prefill(batch.out_cache_loc, batch.input_ids, hc)
        # Intermediate chunks consume the next real prompt token, not the
        # target's sampled token, so each HC row keeps its trained +1 alignment.
        tails = _eagle_prefill_tail_tokens(batch, anchors)
        tokens = shifted_prompt(batch.input_ids, lengths, tails)
        nonfinals = [
            batch.chunked_req_next_prompt_token is not None and req is batch.chunked_req
            for req in batch.reqs
        ]
        # A mixed batch still needs the full path for its final requests. Do
        # not split it and change GEMM shapes just to skip the nonfinal heads.
        head, _ = self.native.forward(
            tokens=tokens,
            hc=hc,
            req_indices=batch.req_pool_indices,
            locations=batch.out_cache_loc,
            prefixes=prefixes,
            lengths=lengths,
            decode=False,
            need_head=not all(nonfinals),
        )
        for i, slot in enumerate(slots):
            total = prefixes[i] + lengths[i]
            nonfinal = nonfinals[i]
            if nonfinal:
                self.prefill_continuations[slot] = (
                    batch.reqs[i],
                    total,
                    tails[i].clone(),
                )
                self.states.pop(slot, None)
            else:
                self.prefill_continuations.pop(slot, None)
                self.states[slot] = PrefixState(
                    batch.reqs[i], total, int(anchors[i]), head[i].clone()
                )

    def _expected_slot_tensor(self, slots, device):
        if not getattr(self, "reuse_slot_ids", False):
            return torch.tensor(slots, device=device, dtype=torch.int64)
        device = torch.device(device)
        stream = (
            torch.cuda.current_stream(device).cuda_stream
            if device.type == "cuda"
            else None
        )
        key = (tuple(slots), device, stream)
        previous = getattr(self, "_slot_ids_cache", None)
        if previous is None or previous[0] != key:
            # One immutable entry: never overwrite storage queued by overlap.
            previous = (key, torch.tensor(slots, device=device, dtype=torch.int64))
            self._slot_ids_cache = previous
        return previous[1]

    def t1(self, batch, block_ids):
        self.wait_commit()
        # B=1 greedy continuation: no per-step sampling tensors, allocations,
        # weight walks or redundant slot dictionary reconstruction. Prefill
        # invalidates the identity cache; non-greedy/debug retain strict reads.
        if (
            self._fast_t1_enabled()
            and len(batch.reqs) == 1
            and batch.sampling_info.is_all_greedy
            and self._fast_t1_request is batch.reqs[0]
        ):
            self.batch, self.sampling = batch, batch.sampling_info
            _, ids, q, self.prepared_embeds = self.state_bank.load_checked(
                batch.req_pool_indices, None, None, block_ids, None, None, check=False
            )
            self.t1_sparse = (ids, q)
            self.graph_used.update(t1_combined=True, conditioner=True)
            return
        states = []
        gpu_state = getattr(self, "gpu_request_state", False)
        fused_read = getattr(self, "fused_state_read", False)
        if gpu_state:
            # Worker Req proxies do not expose scheduler pool indices. Ownership
            # was recorded from the actual GPU mapping during prefill.
            owners = {id(state.request): slot for slot, state in self.states.items()}
            slots = [owners.get(id(request)) for request in batch.reqs]
            if any(
                not isinstance(slot, int) or not 0 < slot < self.state_bank.capacity
                for slot in slots
            ) or len(set(slots)) != len(slots):
                raise RuntimeError("Invalid CPU QSA request ownership")
            expected_slots = self._expected_slot_tensor(slots, block_ids.device)
            if not fused_read:
                torch._assert_async(
                    (expected_slots == batch.req_pool_indices).all(),
                    "QSA request objects and GPU slots disagree",
                )
            for slot, request in zip(slots, batch.reqs):
                state = self.states.get(slot)
                if state is None or state.request is not request:
                    raise RuntimeError("Stale QSA MTP request identity")
                states.append(state)
        else:
            slots = batch.req_pool_indices.tolist()
            for i, (slot, length, anchor) in enumerate(
                zip(slots, batch.seq_lens.tolist(), block_ids[:, 0].tolist())
            ):
                state = self.states.get(slot)
                if (
                    state is None
                    or state.request is not batch.reqs[i]
                    or (state.length, state.anchor) != (length, anchor)
                ):
                    raise RuntimeError("Stale QSA MTP request/anchor/position")
                states.append(state)
        self.current_slots = slots
        self.batch = batch
        self.sampling = batch.sampling_info
        if self.two_graphs:
            sig_ok = (
                self.mtp_tail.fast_signature_ok()
                if hasattr(self.mtp_tail, "fast_signature_ok")
                else (self.mtp_tail.signature() == self.mtp_tail.initial_signature)
            )
            if not sig_ok:
                raise RuntimeError(
                    "DMTP prefetched T1 weights/layout changed; restart required"
                )
            fresh = [i for i, state in enumerate(states) if state.prepared is None]
            if fresh:
                if fused_read:
                    # Fresh rows write the bank before the fused read can guard it.
                    torch._assert_async(
                        (expected_slots == batch.req_pool_indices).all(),
                        "QSA request objects and GPU slots disagree",
                    )
                indices = torch.tensor(
                    fresh, dtype=torch.int64, device=block_ids.device
                )
                if gpu_state:
                    expected = torch.tensor(
                        [[states[i].length, states[i].anchor] for i in fresh],
                        device=block_ids.device,
                        dtype=torch.int64,
                    )
                    torch._assert_async(
                        (
                            expected[:, 0] == batch.seq_lens.index_select(0, indices)
                        ).all()
                        & (expected[:, 1] == block_ids[indices, 0]).all(),
                        "QSA initial MTP request/anchor/position mismatch",
                    )
                self.mtp_tail.stage(block_ids[indices, 0], self.sampling, indices)
                # Only the first prompt initialization is eager. Subsequent
                # states receive these outputs from the previous MTP graph.
                result = self.mtp_tail.forward(
                    torch.stack([states[i].head for i in fresh])
                )
                if self.batched_state:
                    values = (
                        *result,
                        self.mtp_tail.temperatures[: len(fresh)],
                        self.mtp_tail.greedy_mask[: len(fresh)],
                    )
                    if gpu_state:
                        values += (
                            batch.seq_lens.index_select(0, indices).long(),
                            block_ids[indices, 0].long(),
                        )
                    self.state_bank.save(
                        batch.req_pool_indices.index_select(0, indices), values
                    )
                    for index in fresh:
                        states[index].prepared = True
                        states[index].head = None
                else:
                    for row, index in enumerate(fresh):
                        states[index].prepared = tuple(
                            value[row].clone() for value in result
                        )
                        states[index].sampling = (
                            self.mtp_tail.temperatures[row].clone(),
                            self.mtp_tail.greedy_mask[row].clone(),
                        )
            from sglang.srt.speculative.dspark_components.dspark_draft import (
                resolve_greedy_mask,
            )

            current_temp = (
                self.sampling.temperatures.reshape(-1).float().clamp_min(1e-5)
            )
            current_greedy = resolve_greedy_mask(
                bs=len(states), sampling_info=self.sampling, device=block_ids.device
            )
            if fused_read:
                tokens, ids, q, self.prepared_embeds = self.state_bank.load_checked(
                    batch.req_pool_indices,
                    expected_slots,
                    batch.seq_lens,
                    block_ids,
                    current_temp,
                    current_greedy,
                )
            elif self.batched_state:
                values = self.state_bank.load(batch.req_pool_indices)
                tokens, ids, q, self.prepared_embeds, saved_temp, saved_greedy = values[
                    :6
                ]
                if gpu_state:
                    saved_lengths, saved_anchors = values[6:]
                    torch._assert_async(
                        (saved_lengths == batch.seq_lens).all()
                        & (saved_anchors == block_ids[:, 0]).all(),
                        "Stale GPU QSA MTP request/anchor/position",
                    )
            else:
                tokens, ids, q, self.prepared_embeds = (
                    torch.stack([s.prepared[j] for s in states]) for j in range(4)
                )
                saved_temp = torch.stack([s.sampling[0] for s in states])
                saved_greedy = torch.stack([s.sampling[1] for s in states])
            if not fused_read:
                torch._assert_async(
                    (saved_temp == current_temp).all()
                    & (saved_greedy == current_greedy).all(),
                    "DMTP prefetched T1 sampling parameters changed",
                )
                block_ids[:, 1].copy_(tokens[:, 0])
            self.t1_sparse = (ids, q)
            self.graph_used.update(t1_combined=not fresh, conditioner=not fresh)
            if len(batch.reqs) == 1 and self.sampling.is_all_greedy:
                self._fast_t1_request = batch.reqs[0]
            return
        self.hidden = torch.stack([s.head for s in states])
        result = self.t1_combined.run(self.hidden, block_ids, self.sampling)
        if result is None or not self.t1_combined.last_used:
            raise RuntimeError("QSA T1 combined graph unexpectedly unavailable")
        tokens, ids, q, self.prepared_embeds = result
        block_ids[:, 1].copy_(tokens[:, 0])
        self.t1_sparse = (ids, q)
        self.graph_used.update(t1_combined=True, conditioner=True)

    def mask(self, seq_lens):
        # The native DFlash2 backend consumes this checkpoint's SWA contract.
        return None

    def proposal(self, hidden, block_ids, positions):
        # The Next export predicts the successors of T1 from scored rows 1..7.
        # Keep all eight query rows; 718 consumes only the first six predictions.
        if self.two_graphs:
            if not self.graph_used.get("draft"):
                raise RuntimeError(
                    "DMTP two-graph selector requires the DF parent graph"
                )
            bs = hidden.shape[0]
            need_check = (
                (
                    os.getenv("SGLANG_DMTP_QSA_PARITY_CHECK", "0") == "1"
                    and bs not in self.df_checked
                )
                or os.getenv("SGLANG_DMTP_QSA_CHECK_ALL") == "1"
                or os.getenv("SGLANG_DMTP_QSA_RECHECK_ALL") == "1"
            )
            rest, ids, q = self.df_tail.read(bs, clone=need_check)
            if need_check:
                reference = self.df_tail.forward(
                    hidden.flatten(0, 1), block_ids.flatten(), draw_coins=False
                )
                self.df_tail.check((rest, ids, q), reference)
                self.df_checked.add(bs)
        else:
            rest, ids, q = self.tail_selector.run(
                hidden[:, 1 : 1 + self.tail_slots], block_ids[:, 1], self.sampling
            )
            if not self.tail_selector.last_used:
                raise RuntimeError("QSA selector graph unexpectedly unavailable")
        if not self.sampling.is_all_greedy:
            t1_ids, t1_q = self.t1_sparse
            self.worker._selector_sample = (
                torch.cat((t1_ids, ids), 1),
                torch.cat((t1_q, q), 1),
            )
        self.t1_sparse = None
        self.graph_used["tail_selector"] = True
        return torch.cat((block_ids[:, 1:2], rest), 1)

    def commit_async(
        self, candidates, accept_len, bonus, features, new_lengths, locations, *, hc
    ):
        bs = candidates.shape[0]
        graph = getattr(self.native, "graph", None)
        can_overlap = (
            self.two_graphs
            and self.batched_state
            and getattr(self, "gpu_commit", False)
            and graph is not None
            # Production has no parity warmup; debug checks stay synchronous.
            and (
                os.getenv("SGLANG_DMTP_QSA_PARITY_CHECK", "0") != "1"
                or bs in graph.checked
            )
            and os.getenv("SGLANG_DMTP_QSA_CHECK_ALL") != "1"
            and os.getenv("SGLANG_DMTP_QSA_RECHECK_ALL") != "1"
            and candidates.is_cuda
        )
        if not can_overlap:
            return self.commit(
                candidates, accept_len, bonus, features, new_lengths, locations, hc=hc
            )
        if self._commit_stream is None:
            self._commit_stream = torch.cuda.Stream(device=candidates.device)
            self._commit_ready_event = torch.cuda.Event()
            self._commit_done_event = torch.cuda.Event()
            self._commit_inputs_done_event = torch.cuda.Event()
        main_stream = torch.cuda.current_stream()
        commit_stream = self._commit_stream
        self._commit_ready_event.record(main_stream)
        commit_stream.wait_event(self._commit_ready_event)
        with torch.cuda.stream(commit_stream):
            for t in (
                candidates,
                accept_len,
                bonus,
                new_lengths,
                locations,
                hc,
                self.batch.req_pool_indices,
            ):
                if isinstance(t, torch.Tensor):
                    t.record_stream(commit_stream)
            self.commit(
                candidates, accept_len, bonus, features, new_lengths, locations, hc=hc
            )
        self._commit_done_event.record(commit_stream)
        self._commit_pending = True

    def commit(
        self, candidates, accept_len, bonus, features, new_lengths, locations, *, hc
    ):
        if not self.graph_used.get("target") or not self.graph_used.get("draft"):
            raise RuntimeError("DMTP QSA decode must replay both Target and DF graphs")
        bs, width = candidates.shape
        hc = self._hc(hc, bs * width).view(bs, width, -1)
        if self.target_hc_cache is not None:
            self.target_hc_cache.store_verify(locations, candidates, hc, accept_len + 1)
        direct_pack = getattr(self, "direct_pack", False)
        gpu_commit = getattr(self, "gpu_commit", False)
        if gpu_commit:
            counts = totals = anchors = None
        elif direct_pack:
            counts, totals, anchors = torch.stack(
                (accept_len + 1, new_lengths, bonus)
            ).tolist()
        else:
            counts = (accept_len + 1).tolist()
            lengths = torch.tensor(counts, device=candidates.device, dtype=torch.int32)
            tokens = committed_inputs(candidates, lengths, bonus)
        if self.batched_state and not direct_pack:
            totals, anchors = torch.stack((new_lengths, bonus)).tolist()
        elif not self.batched_state:
            totals = new_lengths.tolist()
        prefixes = None if gpu_commit else [n - c for n, c in zip(totals, counts)]
        slots = (
            self.current_slots if direct_pack else self.batch.req_pool_indices.tolist()
        )
        if self.two_graphs:
            self.mtp_tail.stage(bonus, self.sampling)
        if direct_pack:
            from sglang.srt.speculative.dmtp_qsa_pack import pack_committed_inputs

            mapping = getattr(self.native, "private_mapping", None)
            prepared = pack_committed_inputs(
                candidates,
                bonus,
                hc,
                locations,
                self.batch.req_pool_indices,
                prefixes,
                counts,
                mapping.req_to_token if mapping is not None else None,
                self.native.graph.input_staging,
                accept_len=accept_len if gpu_commit else None,
                new_lengths=new_lengths if gpu_commit else None,
            )
            if self._commit_inputs_done_event is not None:
                self._commit_inputs_done_event.record()
            head, _ = self.native.forward(
                tokens=prepared.tokens,
                hc=prepared.hc,
                req_indices=self.batch.req_pool_indices,
                locations=prepared.locations,
                prefixes=prefixes,
                lengths=counts,
                decode=True,
                prepared=prepared,
                need_head=not (self.batched_state and self.two_graphs),
            )
        else:
            valid = (
                torch.arange(width, device=candidates.device)[None] < lengths[:, None]
            )
            head, _ = self.native.forward(
                tokens=tokens[valid],
                hc=hc[valid],
                req_indices=self.batch.req_pool_indices,
                locations=locations[valid],
                prefixes=prefixes,
                lengths=counts,
                decode=True,
            )
        if self.batched_state:
            values = (
                *self.native.graph.tail_result,
                self.mtp_tail.temperatures[:bs],
                self.mtp_tail.greedy_mask[:bs],
            )
            if getattr(self, "gpu_request_state", False):
                values += (new_lengths.long(), bonus.long())
            self.state_bank.save(self.batch.req_pool_indices, values)
        for i in range(bs):
            if self.batched_state:
                self.states[slots[i]] = PrefixState(
                    self.batch.reqs[i],
                    None if gpu_commit else totals[i],
                    None if gpu_commit else anchors[i],
                    None,
                    prepared=True,
                )
                continue
            self.states[slots[i]] = PrefixState(
                self.batch.reqs[i], totals[i], int(bonus[i]), head[i].clone()
            )
            if self.two_graphs:
                self.states[slots[i]].prepared = tuple(
                    value[i].clone() for value in self.native.graph.tail_result
                )
                self.states[slots[i]].sampling = (
                    self.mtp_tail.temperatures[i].clone(),
                    self.mtp_tail.greedy_mask[i].clone(),
                )
        if bs not in self.checked_target and (
            os.getenv("SGLANG_DMTP_QSA_PARITY_CHECK", "0") == "1"
            or os.getenv("SGLANG_DMTP_QSA_CHECK_ALL") == "1"
            or os.getenv("SGLANG_DMTP_QSA_RECHECK_ALL") == "1"
        ):
            logger.info(
                "DMTP_QSA_EXECUTION B=%d target=True draft=True combined=True selector=True mtp_graph=%s",
                bs,
                self.native.graph is not None,
            )
            self.checked_target.add(bs)


class QSAMTPWorker(DFlashWorkerV2):
    def __init__(self, server_args, gpu_id, nccl_port, target_worker):
        profile = parse_qsa_profile(target_worker.model_runner.model_config.hf_config)
        validate_recipe(get_context().config_leaf, profile)
        parallel = get_parallel()
        if (
            parallel.pp_size != 1
            or parallel.attn_cp_size != 1
            or parallel.attn_dp_enabled
        ):
            raise ValueError("DMTP QSA currently supports TP-only execution")
        super().__init__(server_args, gpu_id, nccl_port, target_worker)
        if (
            not hasattr(self.draft_model, "mtp_prefix_conditioner")
            or self.selector is None
        ):
            raise ValueError("QSA Target requires its matching trained HC DMTP draft")
        contract = getattr(self.draft_model, "dmtp_contract", None) or {}
        expected_verify = int(contract.get("verify_slots", self.block_size))
        if int(self.block_size) != expected_verify:
            raise ValueError(
                f"QSA DMTP draft expects verify_slots={expected_verify}, got {self.block_size}"
            )
        draft_slots = int(contract.get("block_size", 8))
        self.draft_model.set_block_size(draft_slots)
        from sglang.srt.speculative.draft_worker_common import (
            make_draft_block_spec_info,
        )

        self._draft_block_spec_info = make_draft_block_spec_info(
            draft_token_num=draft_slots, device=self.device
        )
        self._consecutive_mask = bool(contract.get("consecutive_mask", False))
        self.draft_model.lm_head = self.model_runner.model.lm_head
        self.model_runner.model.model._dmtp_capture_hc = True
        self._dmtp_controller = QSAController(self)
        cond = self.draft_model.mtp_prefix_conditioner
        logger.info(
            "DMTP_QSA_ACTIVE: arch=%s conditioner=%s verify_slots=%d draft_slots=%d tail_slots=%d consecutive_mask=%s block_verification=%s",
            type(self.draft_model).__name__,
            type(cond).__name__,
            self.block_size,
            draft_slots,
            self._dmtp_controller.tail_slots,
            self._consecutive_mask,
            self._block_verification,
        )

    def _should_cache_full_embed_weight(self) -> bool:
        return True

    def _should_cache_full_embed_weight(self) -> bool:
        return True

    def _maybe_build_draft_sampler(self):
        if self._dmtp_controller.two_graphs:
            return self._dmtp_controller.df_tail
        return None

    @property
    def spec_v2_attn_backends(self):
        return (
            *super().spec_v2_attn_backends,
            self._dmtp_controller.native.runner.attn_backend,
        )

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    ):
        super().alloc_memory_pool(
            memory_pool_config, req_to_token_pool, token_to_kv_pool_allocator
        )
        self._dmtp_controller.native.alloc_memory_pool(
            memory_pool_config, req_to_token_pool, token_to_kv_pool_allocator
        )
        if not self.server_args.disable_radix_cache:
            from sglang.srt.speculative.dmtp_qsa_prefix_cache import TargetHCCache

            pool = self.model_runner.token_to_kv_pool
            layer = next(iter(pool.full_attention_layer_id_mapping))
            rows = pool.layer_router.read(layer).key().shape[0]
            model = self.model_runner.model.model
            cache = TargetHCCache(
                rows,
                model.hc_count * model.hidden_size,
                dtype=self.model_runner.dtype,
                device=self.device,
            )
            self._dmtp_controller.target_hc_cache = cache
            logger.info(
                "DMTP_QSA_TARGET_HC_CACHE rows=%d bytes=%d "
                "native_prefix_mode=private_rebuild",
                rows,
                cache.nbytes,
            )
        if self._dmtp_controller.batched_state:
            from sglang.srt.speculative.dmtp_qsa_state import PrefetchedT1State

            self._dmtp_controller.state_bank = PrefetchedT1State(
                req_to_token_pool.req_to_token.shape[0]
            )

    def init_attention_backends(self):
        super().init_attention_backends()
        self._dmtp_controller.native.init_attention_backends()

    def init_cuda_graphs(self):
        controller = self._dmtp_controller
        if controller.two_graphs:
            from sglang.srt.speculative.dmtp_graph_tails import DMTPGraphSamplingTail

            controller.mtp_tail = DMTPGraphSamplingTail(controller, t1=True)
            controller.df_tail = DMTPGraphSamplingTail(controller, t1=False)
            controller.df_checked = set()
            controller.native.tail = controller.mtp_tail
        config = deepcopy(get_exec().graph.cuda_graph_config)
        config.decode.bs = list(range(1, get_schedule().max_running_requests + 1))
        with scoped_config(
            speculative_num_draft_tokens=controller.draft_slots,
            cuda_graph_config=config,
            disable_cuda_graph_padding=True,
        ):
            super().init_cuda_graphs()
        if controller.two_graphs:
            controller.df_tail.freeze_outputs()
        if self._full_embed_gpu is not None:
            self._dmtp_controller.native.runner.model._full_embed_gpu = (
                self._full_embed_gpu
            )
        self._dmtp_controller.native.init_cuda_graphs()
        self._dmtp_controller.init_graphs()

    def weight_update_runners(self):
        raise NotImplementedError(
            "QSA DMTP live weight updates require joint state invalidation; restart instead"
        )
