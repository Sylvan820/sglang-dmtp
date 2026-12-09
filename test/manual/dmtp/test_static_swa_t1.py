"""CPU contracts for the 2k latency optimizations."""
import ast
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
import triton

ROOT = Path(__file__).resolve().parents[3] / "python/sglang/srt"


def method(file, name, scope):
    tree = ast.parse((ROOT / file).read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), file, "exec"), scope)
    return scope[name]


class StateReadTest(unittest.TestCase):
    def test_static_read_reuses_storage_and_strict_rejects_stale(self):
        spec = importlib.util.spec_from_file_location(
            "opt_state", ROOT / "speculative/dmtp_qsa_state.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        bank = module.PrefetchedT1State(3)
        slots = torch.tensor([1])
        lengths = torch.tensor([2051])
        temp = torch.tensor([1e-5])
        greedy = torch.tensor([True])
        ids = torch.tensor([[7, 0, 0, 0, 0, 0, 0, 0]])
        saved = (torch.tensor([[11]]), torch.ones(1, 1, 16, dtype=torch.long),
                 torch.ones(1, 1, 16), torch.ones(1, 8, 4),
                 temp, greedy, lengths, ids[:, 0].clone())
        bank.save(slots, saved)
        first = bank.load_checked(slots, slots, lengths, ids, temp, greedy)
        second = bank.load_checked(slots, slots, lengths, ids, temp, greedy)
        self.assertEqual([v.data_ptr() for v in first], [v.data_ptr() for v in second])
        self.assertEqual(ids[0, 1], 11)
        with self.assertRaises(RuntimeError):
            bank.load_checked(slots, slots, lengths + 1, ids, temp, greedy)
        ids[:, 1] = 0
        third = bank.load_checked(slots, None, None, ids, None, None, check=False)
        self.assertEqual([v.data_ptr() for v in first], [v.data_ptr() for v in third])
        self.assertEqual(ids[0, 1], 11)
        for a, b in zip(third, saved[:4]):
            self.assertTrue(torch.equal(a, b))

    def test_production_state_gate_debug_overrides(self):
        fn = method("speculative/dmtp_qsa_worker.py", "_fast_t1_enabled", {"os": os})
        controller = NS(two_graphs=True, fused_state_read=True, gpu_request_state=True)
        flags = ["SGLANG_DMTP_QSA_PARITY_CHECK", "SGLANG_DMTP_QSA_CHECK_ALL",
                 "SGLANG_DMTP_QSA_RECHECK_ALL"]
        with patch.dict(os.environ, {f: "0" for f in flags}):
            self.assertTrue(fn(controller))
            for f in flags:
                with patch.dict(os.environ, {f: "1"}):
                    self.assertFalse(fn(controller))

    def test_deferred_wait_keeps_borrowed_input_dependency(self):
        worker = (ROOT / "speculative/dmtp_qsa_worker.py").read_text()
        commit = ast.unparse(next(n for n in ast.walk(ast.parse(worker))
                                 if isinstance(n, ast.FunctionDef) and n.name == "commit"))
        self.assertLess(commit.index("pack_committed_inputs(candidates"),
                        commit.index("self._commit_inputs_done_event.record()"))
        self.assertLess(commit.index("self._commit_inputs_done_event.record()"),
                        commit.index("self.native.forward(tokens=prepared.tokens"))
        source = (ROOT / "speculative/dflash_worker_v2.py").read_text()
        self.assertIn("self._dmtp_controller.wait_commit_inputs()", source)
        deferred = source[source.index("if defer_t1:\n                graph ="):]
        self.assertLess(deferred.index("graph.load_batch(forward_batch)"),
                        deferred.index("dmtp.t1(batch, draft_ids)"))


class HostPlanTest(unittest.TestCase):
    def test_prefill_buckets_preserve_gdn_chunk_sizes(self):
        scope = {"triton": triton, "GDN_CHUNK_SIZE": 64}
        path = "layers/attention/linear/gdn_prefill_graph.py"
        method(path, "chunk_o_block_size", scope)
        fn = method(path, "buckets_keep_chunk_o_block_size", scope)
        self.assertFalse(fn([4, 4096]))
        self.assertTrue(fn([4, 16, 32, 4096]))

    def test_static_gpu_layout_cpu_contract(self):
        fn = method("layers/attention/flashinfer_backend.py", "_dmtp_b1_static_layout",
                    {"torch": torch})
        wrapper = NS(_qo_indptr_buf=torch.empty(2, dtype=torch.int32),
                     _paged_kv_indptr_buf=torch.empty(2, dtype=torch.int32))
        pointers = None
        for prefix in (0, 3, 2047, 2048, 2051, 4096):
            qo, kv, lengths = fn(wrapper, torch.tensor([prefix]), 8)
            self.assertEqual(qo.tolist(), [0, 8])
            self.assertEqual(kv.tolist(), [0, prefix + 8])
            self.assertEqual(lengths.tolist(), [prefix + 8])
            current = [x.data_ptr() for x in (qo, kv, lengths)]
            if pointers is not None:
                self.assertEqual(current, pointers)
            pointers = current

    def test_b1_window_bounds_and_cache_refresh(self):
        fn = method("layers/attention/flashinfer_backend.py", "_dmtp_b1_host_layout",
                    {"torch": torch})
        wrapper = NS()
        for prefix in (0, 3, 2047, 2048, 2051, 4096, 32768):
            for width in (8, 9):
                for window in (-1, 2048):
                    # Prefix and query widths must be exact, not reservations.
                    total = torch.tensor([prefix + width])
                    result = fn(wrapper, total, width, window)
                    qo, ptr, lens, maximum = result
                    exact = (prefix if window < 0 else min(prefix, window)) + width
                    self.assertEqual(maximum, exact)
                    self.assertEqual(qo.tolist(), [0, width])
                    self.assertEqual(ptr.tolist(), [0, maximum])
                    self.assertEqual(lens.tolist(), [maximum])
                    again = fn(wrapper, total, width, window)
                    self.assertIs(result, again)
        with self.assertRaises(ValueError):
            fn(wrapper, torch.tensor([10, 20]), 8, 2048)

    def test_target_width_cannot_leak_into_draft_host_plan(self):
        source = (ROOT / "speculative/dflash_worker_v2.py").read_text()
        self.assertIn("seq_lens_cpu.add_(draft_slots)", source)
        self.assertNotIn("seq_lens_cpu.add_(block_size)", source)
        self.assertIn("verify_host_seq_lens = seq_lens_cpu_backup + block_size", source)
        self.assertIn("dmtp_exact_host_lens", source)



if __name__ == "__main__":
    unittest.main()
