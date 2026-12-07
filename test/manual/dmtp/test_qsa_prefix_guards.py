"""Dependency-free checks of the real QSA configuration guard."""

import ast
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

SOURCE = (
    Path(__file__).resolve().parents[3]
    / "python/sglang/srt/speculative/dmtp_qsa_worker.py"
)
tree = ast.parse(SOURCE.read_text())
guard = next(
    n
    for n in tree.body
    if isinstance(n, ast.FunctionDef) and n.name == "validate_recipe"
)
namespace = {"os": os}
exec(compile(ast.Module(body=[guard], type_ignores=[]), str(SOURCE), "exec"), namespace)
validate_recipe = namespace["validate_recipe"]


class PrefixGuardTest(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(
            page_size=64,
            speculative_num_draft_tokens=8,
            enable_lora=False,
            enable_two_batch_overlap=False,
            enable_unified_memory=False,
            enable_dp_attention=False,
            disable_overlap_schedule=True,
            disable_radix_cache=False,
            mamba_radix_cache_strategy="extra_buffer",
            language_model_only=True,
            enable_hierarchical_cache=False,
            enable_lmcache=False,
            radix_cache_backend=None,
            disaggregation_mode="null",
            quantization=None,
            chunked_prefill_size=4096,
            speculative_draft_window_size=None,
            max_running_requests=32,
        )

    def validate(self, **changes):
        validate_recipe(
            dict(self.cfg, **changes).__getitem__, SimpleNamespace(compress_ratio=4)
        )

    def test_chunked_and_full_prefill(self):
        for size in (-1, 64, 2048, 4096):
            with self.subTest(size=size):
                self.validate(chunked_prefill_size=size)

    def test_original_no_cache_path(self):
        self.validate(
            disable_radix_cache=True,
            mamba_radix_cache_strategy="no_buffer",
            chunked_prefill_size=-1,
        )

    def test_misaligned_chunks_rejected(self):
        for size in (None, 0, 32, 65):
            with self.subTest(size=size), self.assertRaises(ValueError):
                self.validate(chunked_prefill_size=size)

    def test_missing_checkpoints_rejected(self):
        with self.assertRaises(ValueError):
            self.validate(mamba_radix_cache_strategy="no_buffer")

    def test_multimodal_rejected(self):
        with self.assertRaises(ValueError):
            self.validate(language_model_only=False)

    def test_external_cache_backends_rejected(self):
        for key, value in (
            ("enable_hierarchical_cache", True),
            ("enable_lmcache", True),
            ("radix_cache_backend", "custom"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(**{key: value})

    def test_disaggregated_execution_rejected(self):
        with self.assertRaises(ValueError):
            self.validate(disaggregation_mode="prefill")

    def test_quantized_weights_rejected(self):
        with self.assertRaises(ValueError):
            self.validate(quantization="fp8")


if __name__ == "__main__":
    unittest.main()
