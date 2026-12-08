"""Bit-exact pool regression tests; run with --device cpu or --device cuda:0.

Load the actual helpers without importing the GPU-only serving stack.
Every FP8 row contains all 256 encodings, including NaNs and signed zero.
"""

import argparse
import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

SOURCE = (
    Path(__file__).resolve().parents[3]
    / "python/sglang/srt/speculative/dmtp_qsa_graph.py"
)
NAMES = {
    "_pool_index_view",
    "_snapshot_pool_rows",
    "snapshot_pool",
    "restore_pool",
    "assert_pool",
    "assert_prefill_pool",
}
scope = {"torch": torch}
exec(
    compile(
        ast.Module(
            body=[
                node
                for node in ast.parse(SOURCE.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name in NAMES
            ],
            type_ignores=[],
        ),
        str(SOURCE),
        "exec",
    ),
    scope,
)
snapshot_pool = scope["snapshot_pool"]
restore_pool = scope["restore_pool"]
assert_pool = scope["assert_pool"]
assert_prefill_pool = scope["assert_prefill_pool"]
FP8_DTYPES = [
    getattr(torch, name)
    for name in (
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
    )
    if hasattr(torch, name)
]
DEVICE = "cpu"


def raw(tensor):
    return tensor.contiguous().view(torch.uint8)


def make_buffer(dtype, layout):
    width = 256 if dtype in FP8_DTYPES else 8
    if layout == "transpose":
        backing = torch.empty((width, 64), dtype=dtype, device=DEVICE)
        buffer = backing.t()
    elif layout == "strided":
        backing = torch.empty((128, width * 2), dtype=dtype, device=DEVICE)
        buffer = backing[1::2, ::2]
    else:
        backing = buffer = torch.empty((64, width), dtype=dtype, device=DEVICE)
    # Initialize the backing too, so holes outside a strided view can be checked.
    if dtype in FP8_DTYPES:
        backing.view(torch.uint8).fill_(93)
        buffer.view(torch.uint8).copy_(
            torch.arange(256, dtype=torch.uint8, device=DEVICE)
        )
    else:
        backing.fill_(1)
        buffer.copy_(
            torch.arange(64 * width, device=DEVICE).reshape(64, width).to(dtype)
        )
    return buffer, backing


class FP8PoolSnapshotTest(unittest.TestCase):
    def pool(self, dtype, layout):
        pairs = [
            make_buffer(d, layout)
            for d in (
                dtype,
                torch.bfloat16,
                torch.float16,
                torch.float32,
                dtype,
                torch.bfloat16,
                torch.int64,
                dtype,
                torch.int32,
                torch.uint8,
            )
        ]
        buffers = [b for b, _ in pairs]
        pool = NS(
            full_attention_layer_id_mapping={2: 0, 7: 1},
            get_kv_buffer=lambda layer: buffers[:2] if layer == 2 else buffers[2:4],
            qsa_ring_size=4,
            qsa_compress_ratio=4,
            qsa_key_state_buffer_pool=buffers[4:6],
            qsa_rope_position_buffer=buffers[6],
            qsa_compressed_k_buffer_pool=buffers[7:],
        )
        locations = torch.tensor(
            [31, 1, 31, 7, 8, 32], dtype=torch.int32, device=DEVICE
        )
        reqs = torch.tensor([3, 1, 3], dtype=torch.int32, device=DEVICE)
        return pool, pairs, locations, reqs

    def test_all_encodings_mixed_pools_and_noncontiguous_restore(self):
        for dtype in FP8_DTYPES:
            for layout in ("contiguous", "transpose", "strided"):
                with self.subTest(dtype=dtype, layout=layout, device=DEVICE):
                    pool, pairs, locations, reqs = self.pool(dtype, layout)
                    saved = snapshot_pool(pool, locations, reqs)
                    self.assertEqual(len(saved), len(pairs))
                    untouched = []
                    for (buffer, rows, value), (original, backing) in zip(saved, pairs):
                        self.assertIs(buffer, original)
                        self.assertEqual(value.dtype, buffer.dtype)
                        self.assertNotEqual(value.data_ptr(), buffer.data_ptr())
                        expected_rows = (
                            [0, 1, 7, 8, 31, 32]
                            if len(untouched) < 4
                            else list(range(8)) + list(range(12, 16))
                            if len(untouched) < 7
                            else [0, 1, 2, 7, 8]
                        )
                        self.assertEqual(rows.tolist(), expected_rows)
                        torch.testing.assert_close(
                            raw(value),
                            raw(buffer).index_select(0, rows),
                            rtol=0,
                            atol=0,
                        )
                        if dtype == buffer.dtype:
                            torch.testing.assert_close(
                                raw(value),
                                torch.arange(
                                    256, dtype=torch.uint8, device=DEVICE
                                ).expand_as(value),
                                rtol=0,
                                atol=0,
                            )
                        untouched.append((backing, raw(backing).clone()))
                        # Corrupt only the selected rows, including the sink.
                        indexable = (
                            buffer.view(torch.uint8)
                            if buffer.dtype in FP8_DTYPES
                            else buffer
                        )
                        indexable.index_fill_(0, rows, 17)
                    with self.assertRaises(AssertionError):
                        assert_pool(saved)
                    restore_pool(saved)
                    assert_pool(saved)
                    self.assertEqual(assert_prefill_pool(saved, pool), 0)
                    for backing, expected in untouched:
                        torch.testing.assert_close(
                            raw(backing), expected, rtol=0, atol=0
                        )
                    # Restoring a second time is safe, and unselected rows stay untouched.
                    buffer, rows, _ = saved[0]
                    buffer.view(torch.uint8)[63].fill_(29)
                    restore_pool(saved)
                    self.assertTrue((buffer.view(torch.uint8)[63] == 29).all().item())
                    assert_pool(saved)

    def test_prefill_only_ignores_unowned_ring_dump(self):
        for dtype in FP8_DTYPES:
            for layout in ("contiguous", "transpose", "strided"):
                with self.subTest(dtype=dtype, layout=layout, device=DEVICE):
                    pool, _, locations, reqs = self.pool(dtype, layout)
                    saved = snapshot_pool(pool, locations, reqs)
                    ring = pool.qsa_key_state_buffer_pool[0].view(torch.uint8)
                    # +0 versus -0 is numerically equal in e4m3fn/e5m2 but not bitwise.
                    ring[0, 0] = 128
                    self.assertEqual(assert_prefill_pool(saved, pool), 1)
                    with self.assertRaises(AssertionError):
                        assert_pool(saved)
                    ring[4, 0] = 128
                    with self.assertRaises(AssertionError):
                        assert_prefill_pool(saved, pool)
                    restore_pool(saved)
                    pool.qsa_rope_position_buffer[4, 0] = -1
                    with self.assertRaises(AssertionError):
                        assert_prefill_pool(saved, pool)
                    restore_pool(saved)
                    # Full and compressed sink rows remain strict.
                    for buffer in (
                        pool.get_kv_buffer(2)[0],
                        pool.qsa_compressed_k_buffer_pool[0],
                    ):
                        buffer.view(torch.uint8)[0, 255] = 254
                        with self.assertRaises(AssertionError):
                            assert_prefill_pool(saved, pool)
                        restore_pool(saved)

    def test_empty_locations_and_optional_requests(self):
        for dtype in FP8_DTYPES:
            with self.subTest(dtype=dtype, device=DEVICE):
                pool, _, locations, _ = self.pool(dtype, "strided")
                saved = snapshot_pool(pool, locations[:0])
                self.assertEqual(len(saved), 4)
                self.assertTrue(all(rows.tolist() == [0] for _, rows, _ in saved))
                restore_pool(saved)
                assert_pool(saved)
                # Only the inert ring exists; the active selection is empty.
                saved = snapshot_pool(pool, locations[:0], locations[:0])
                pool.qsa_key_state_buffer_pool[0].view(torch.uint8)[0, 0] = 128
                self.assertEqual(assert_prefill_pool(saved, pool), 1)
                restore_pool(saved)
                assert_pool(saved)

    def test_noncontiguous_snapshot_values(self):
        for dtype in FP8_DTYPES:
            with self.subTest(dtype=dtype, device=DEVICE):
                pool, _, locations, reqs = self.pool(dtype, "transpose")
                saved = snapshot_pool(pool, locations, reqs)
                strided_saved = []
                for buffer, rows, value in saved:
                    backing = torch.empty(
                        (value.shape[0], value.shape[1] * 2),
                        dtype=value.dtype,
                        device=DEVICE,
                    )
                    strided = backing[:, ::2]
                    if value.dtype in FP8_DTYPES:
                        strided.view(torch.uint8).copy_(raw(value))
                        buffer.view(torch.uint8).index_fill_(0, rows, 19)
                    else:
                        strided.copy_(value)
                        buffer.index_fill_(0, rows, 19)
                    self.assertFalse(strided.is_contiguous())
                    strided_saved.append((buffer, rows, strided))
                restore_pool(strided_saved)
                assert_pool(saved)
                assert_pool(strided_saved)
                self.assertEqual(assert_prefill_pool(strided_saved, pool), 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args, remaining = parser.parse_known_args()
    DEVICE = args.device
    print(f"FP8 pool tests: {DEVICE}; dtypes={FP8_DTYPES}", flush=True)
    unittest.main(argv=[sys.argv[0], *remaining])
