"""Dependency-free checks for KV-only eligibility and eager/full dispatch."""

import ast
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[3]
PATH = ROOT / "python/sglang/srt/speculative/dmtp_qsa_kv_only.py"
spec = importlib.util.spec_from_file_location("kv_only_contract", PATH)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
source = ROOT / "python/sglang/srt/speculative/dmtp_qsa_native.py"
tree = ast.parse(source.read_text())
native = next(
    n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NativeQSAMTP"
)
dispatch = next(
    n
    for n in native.body
    if isinstance(n, ast.FunctionDef) and n.name == "_forward_prefill_checked"
)
scope = {}
exec(compile(ast.Module(body=[dispatch], type_ignores=[]), str(source), "exec"), scope)


class KVOnlyContractTest(unittest.TestCase):
    def setUp(self):
        self.layer = NS(is_qsa=True, ple=None)
        self.model = NS(
            model=NS(layers=[self.layer], start_layer=0, end_layer=1),
            pp_group=NS(is_first_rank=True, is_last_rank=True),
        )
        self.parallel = NS(
            attn_dp_size=1,
            attn_cp_size=1,
            moe_ep_size=1,
            enable_attn_tp_input_scattered=False,
            enable_layernorm_sp=False,
        )
        self.controller = NS(
            kv_only_prefill=True,
            runner=NS(
                prefill_cuda_graph_runner=None,
                forward=Mock(return_value=NS(can_run_graph=False)),
            ),
            _forward_kv_only_checked=Mock(return_value="kv-only"),
        )

    def run_forward(self, decode=False, need_head=False):
        return scope["_forward_prefill_checked"](
            self.controller,
            "batch",
            "locations",
            "requests",
            decode=decode,
            need_head=need_head,
        )

    def test_single_layer_qsa_eligible(self):
        self.assertTrue(helper.supports_kv_only(self.model, self.parallel))

    def test_multiple_layers_rejected(self):
        self.model.model.layers.append(self.layer)
        self.assertFalse(helper.supports_kv_only(self.model, self.parallel))

    def test_distributed_rows_rejected(self):
        for key in ("attn_dp_size", "attn_cp_size", "moe_ep_size"):
            with self.subTest(key=key):
                setattr(self.parallel, key, 2)
                self.assertFalse(helper.supports_kv_only(self.model, self.parallel))
                setattr(self.parallel, key, 1)

    def test_scattered_and_sequence_parallel_rejected(self):
        for key in ("enable_attn_tp_input_scattered", "enable_layernorm_sp"):
            with self.subTest(key=key):
                setattr(self.parallel, key, True)
                self.assertFalse(helper.supports_kv_only(self.model, self.parallel))
                setattr(self.parallel, key, False)

    def test_non_qsa_or_ple_rejected(self):
        self.layer.is_qsa = False
        self.assertFalse(helper.supports_kv_only(self.model, self.parallel))
        self.layer.is_qsa = True
        self.layer.ple = object()
        self.assertFalse(helper.supports_kv_only(self.model, self.parallel))

    def test_intermediate_chunk_uses_kv_only(self):
        self.assertEqual(self.run_forward(), "kv-only")
        self.controller.runner.forward.assert_not_called()

    def test_final_chunk_uses_full_forward(self):
        self.run_forward(need_head=True)
        self.controller.runner.forward.assert_called_once_with("batch")
        self.controller._forward_kv_only_checked.assert_not_called()

    def test_decode_uses_full_forward(self):
        self.run_forward(decode=True)
        self.controller.runner.forward.assert_called_once_with("batch")

    def test_unsupported_layout_falls_back(self):
        self.controller.kv_only_prefill = False
        self.run_forward()
        self.controller.runner.forward.assert_called_once_with("batch")

    def test_native_prefill_graph_rejected(self):
        self.controller.runner.prefill_cuda_graph_runner = object()
        with self.assertRaisesRegex(RuntimeError, "remain eager"):
            self.run_forward()

    def test_accidental_graph_replay_rejected(self):
        self.controller.runner.forward.return_value.can_run_graph = True
        with self.assertRaisesRegex(RuntimeError, "must not replay"):
            self.run_forward(need_head=True)


if __name__ == "__main__":
    unittest.main()
