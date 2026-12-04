"""Exercise the actual draft forward against both decoder-layer APIs."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch


class HCForwardContractTest(unittest.TestCase):
    def run_forward(self, use_hc):
        path = Path(__file__).resolve().parents[3] / "python/sglang/srt/models/dflash.py"
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DFlashDraftModel")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
        scope = dict(torch=torch, LogitsProcessorOutput=NS)
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method], type_ignores=[])
        ast.fix_missing_locations(module)
        exec(compile(module, str(path), "exec"), scope)
        def hc_layer(positions, hidden, batch, residual):
            return hidden + 1, None
        def ordinary_layer(positions, hidden, batch, residual, output_conv):
            return hidden + 1, None, None
        owner = NS(use_hc=use_hc, hc_count=4, config=NS(hidden_size=8),
                   draft_config=NS(is_mla=False), hc_mixer=None, norm=lambda x: x,
                   layers=[hc_layer if use_hc else ordinary_layer])
        embeddings = torch.arange(16).reshape(2, 8).float()
        output = scope["forward"](owner, None, torch.arange(2), NS(), input_embeds=embeddings)
        torch.testing.assert_close(output.hidden_states, embeddings + 1, rtol=0, atol=0)
        self.assertIsNone(output.next_token_logits)

    def test_hc_decoder_pair(self):
        self.run_forward(True)

    def test_dense_decoder_triple(self):
        self.run_forward(False)


if __name__ == "__main__":
    unittest.main()
