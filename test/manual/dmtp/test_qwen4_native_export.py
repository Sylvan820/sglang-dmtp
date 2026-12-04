"""CPU regressions for native Qwen4 config and trained T1 residual routing."""

from types import SimpleNamespace
import unittest

import torch

from sglang.srt.configs.qwen4_exp import Qwen4MoeConfig, Qwen4MoeTextConfig
from sglang.srt.speculative.dflash2_anchor_window import requires_anchor_window
from sglang.srt.speculative.dmtp_qsa_contract import (
    FrozenT1LowRankResidualConditioner,
    build_t1_conditioner,
    is_dmtp_draft_config,
    validate_draft_contract,
)


class DFlash2DraftModel:
    def __init__(self, cfg, conditioner=False):
        self.config = SimpleNamespace(
            dflash_config=cfg, num_hidden_layers=5, block_size=8,
            layer_types=["full_attention"] * 5, sliding_window=None,
            use_sliding_window=False,
        )
        if conditioner:
            self.mtp_prefix_conditioner = object()


class Qwen4NativeExportTest(unittest.TestCase):
    def config(self, **overrides):
        dc = dict(mtp=True, mtp_prefix=True, mtp_t1_input_slot=1,
                  mtp_t1_residual_rank=4, block_size=8)
        dc.update(overrides)
        return SimpleNamespace(
            architectures=["DFlash2DraftModel"], hidden_size=8,
            rms_norm_eps=1e-6, dflash_config=dc,
        )

    def test_moe_nested_config_initializes_inherited_defaults_and_roundtrips(self):
        cfg = Qwen4MoeConfig(text_config=dict(hidden_size=2048, num_hidden_layers=40))
        self.assertIsInstance(cfg.text_config, Qwen4MoeTextConfig)
        self.assertEqual(cfg.text_config.hidden_size, 2048)
        self.assertEqual(cfg.text_config.hc_count, Qwen4MoeTextConfig().hc_count)
        restored = Qwen4MoeConfig.from_dict(cfg.to_dict())
        self.assertIsInstance(restored.text_config, Qwen4MoeTextConfig)
        self.assertEqual(restored.text_config.hidden_size, 2048)
        self.assertEqual(restored.text_config.hc_count, cfg.text_config.hc_count)

    def test_generic_arch_with_mtp_config_selects_lowrank_residual(self):
        cfg = self.config()
        self.assertTrue(is_dmtp_draft_config(cfg))
        self.assertIsInstance(build_t1_conditioner(cfg), FrozenT1LowRankResidualConditioner)
        self.assertEqual(validate_draft_contract(cfg)["verify_slots"], 8)
        cfg.dflash_config.update(dflash_proposal_token_count=7, total_proposal_token_count=9)
        self.assertEqual(validate_draft_contract(cfg)["tail_slots"], 7)
        self.assertEqual(validate_draft_contract(cfg)["verify_slots"], 9)

    def test_invalid_t1_input_slot_is_reported_as_value_error(self):
        with self.assertRaisesRegex(ValueError, "mtp_t1_input_slot=0"):
            validate_draft_contract(self.config(mtp_t1_input_slot=0))

    def test_lowrank_is_linear_and_changes_only_t1(self):
        torch.manual_seed(1)
        module = build_t1_conditioner(self.config())
        embeddings, hidden = torch.randn(2, 8, 8), torch.randn(2, 8)
        expected = embeddings.clone()
        expected[:, 1] += module.proj(module.down_proj(module.norm(hidden)))
        torch.testing.assert_close(module(embeddings, hidden), expected, rtol=0, atol=0)
        result = embeddings.clone()
        self.assertIs(module.forward_inplace(result, hidden), result)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(embeddings[:, 0], expected[:, 0], rtol=0, atol=0)
        torch.testing.assert_close(embeddings[:, 2:], expected[:, 2:], rtol=0, atol=0)

    def test_ordinary_dflash2_keeps_uniform_swa4096(self):
        cfg = dict(swa_window_size=4096, block_size=8,
                   block_attention="bidirectional", context_kv_boundary="strictly_before_anchor")
        self.assertTrue(requires_anchor_window(DFlash2DraftModel(cfg)))
        with self.assertRaises(ValueError):
            requires_anchor_window(DFlash2DraftModel(dict(cfg, swa_window_size=2048)))
        with self.assertRaises(ValueError):
            requires_anchor_window(DFlash2DraftModel(dict(cfg, mtp_prefix=True)))

    def test_trained_mixed_window_dmtp_bypasses_ordinary_adapter(self):
        cfg = dict(mtp=True, mtp_prefix=True, swa_window_size=2048, block_size=8)
        model = DFlash2DraftModel(cfg, conditioner=True)
        model.config.layer_types = ["sliding_attention"] * 4 + ["full_attention"]
        model.config.use_sliding_window = True
        self.assertFalse(requires_anchor_window(model))
        self.assertFalse(requires_anchor_window(DFlash2DraftModel({})))


if __name__ == "__main__":
    unittest.main()
