import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(all(importlib.util.find_spec(n) for n in ("torch", "safetensors")), "install model extra")
class Qwen4GDNLayerTest(unittest.TestCase):
    def setUp(self):
        import torch
        from safetensors.torch import save_file

        from myvllm.models.qwen4_moe import Qwen4MoE
        from myvllm.models.qwen4_ple import Qwen4PLE
        from myvllm.models.qwen4_residual import Qwen4GatedResidual
        from myvllm.models.qwen_text import GatedDeltaNet

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        cfg = SimpleNamespace(
            model_type="qwen4_moe_text", layer_types=["linear_attention", "linear_attention", "full_attention"],
            num_hidden_layers=3, hidden_size=8, hc_count=2, hc_lowrank=4, hidden_act="silu",
            linear_num_key_heads=1, linear_key_head_dim=4, linear_num_value_heads=2, linear_value_head_dim=3,
            linear_conv_kernel_dim=4, rms_norm_eps=1e-6, output_gate_type="sigmoid", num_experts=3,
            num_experts_per_tok=2, moe_intermediate_size=6, shared_expert_intermediate_size=4,
            ple_layer_ids=[2], eos_token_id=9, ngram_size=3, heads_per_ngram=1, ple_conv_kernel_size=2,
            ple_embed_dim=4, make_ngram_vocab_size_divisible_by=1, split_ngram_parts=1)
        (self.path / "config.json").write_text(json.dumps({"text_config": vars(cfg)}))
        rng = torch.Generator().manual_seed(73)
        weights = {}
        for i in (0, 1):
            prefix = f"model.language_model.layers.{i}."
            modules = {"linear_attn": GatedDeltaNet(cfg), "mlp": Qwen4MoE(cfg)}
            for stage in ("attn", "mlp"):
                modules[stage + "_hyper_connection"] = Qwen4GatedResidual(8, 2, 4, cfg.rms_norm_eps)
            if i == 1:
                modules["ple"] = Qwen4PLE(cfg)
                ple = prefix + "ple.ple_embedding."
                weights.update({
                    ple + "layer_multipliers": torch.tensor([3, 5, 7]),
                    ple + "ngram_heads_offsets": torch.tensor([0, 7]),
                    ple + "ngram_heads_vocab_sizes": torch.tensor([7, 11]),
                    ple + "ngram_embedding.shard_0.weight": torch.randn(18, 2, generator=rng).bfloat16(),
                })
            for name, module in modules.items():
                for key, value in module.state_dict().items():
                    weights[prefix + name + "." + key] = (torch.randn(value.shape, generator=rng) * .4).bfloat16()
        save_file(weights, self.path / "layer.safetensors")

    def test_chunk_fork_and_failed_continuation(self):
        import torch
        from myvllm.models.qwen4_decoder import load_qwen4_gdn_layer

        tokens = torch.tensor([7, 1, 2, 3, 9, 7, 2, 8, 5])
        x = torch.randn(len(tokens), 16, generator=torch.Generator().manual_seed(42)).bfloat16()
        for i in (0, 1):
            with self.subTest(layer=i):
                layer = load_qwen4_gdn_layer(self.path, i)
                prefix_out, state = layer(x[:4], tokens[:4])
                self.assertEqual(state.gdn.history.shape, (14, 3))
                self.assertEqual(state.gdn.memory.shape, (2, 4, 3))
                self.assertEqual(state.gdn.memory.dtype, torch.float32)
                self.assertEqual(state.ple is not None, i == 1)
                memory = state.gdn.memory.clone()
                history = state.gdn.history.clone()
                with patch.object(layer.mlp, "forward", side_effect=RuntimeError("injected failure")):
                    with self.assertRaisesRegex(RuntimeError, "injected failure"):
                        layer(x[4:7], tokens[4:7], state)
                for tail in ([4], [5, 6, 7], [4, 5, 6, 7, 8]):
                    rows = [0, 1, 2, 3, *tail]
                    expected, full = layer(x[rows], tokens[rows])
                    output, chunk = layer(x[tail], tokens[tail], state)
                    torch.testing.assert_close(torch.cat([prefix_out, output]), expected)
                    torch.testing.assert_close(chunk.gdn.memory, full.gdn.memory)
                    torch.testing.assert_close(chunk.gdn.history, full.gdn.history)
                    if chunk.ple is not None:
                        torch.testing.assert_close(chunk.ple.token_history, full.ple.token_history)
                        torch.testing.assert_close(chunk.ple.conv_history, full.ple.conv_history)
                torch.testing.assert_close(state.gdn.history, history, atol=0, rtol=0)
                torch.testing.assert_close(state.gdn.memory, memory, atol=0, rtol=0)
                with self.assertRaisesRegex(ValueError, "per token ID"):
                    layer(x[:2], tokens[:1])
                if i == 0:
                    no_ple_state = state
                else:
                    with self.assertRaisesRegex(ValueError, "PLE configuration"):
                        layer(x[:1], tokens[:1], no_ple_state)

    def test_output_gate_and_layer_selection(self):
        import torch
        from myvllm.models.qwen4_decoder import load_qwen4_gdn_layer
        from myvllm.models.qwen_text import DeltaNorm

        with self.assertRaisesRegex(ValueError, "GDN decoder layer"):
            load_qwen4_gdn_layer(self.path, 2)
        norm = load_qwen4_gdn_layer(self.path, 0).linear_attn.norm
        x = torch.ones(1, 3, dtype=torch.bfloat16)
        gate = torch.zeros_like(x)
        torch.testing.assert_close(norm(x, gate), (norm.weight * .5).unsqueeze(0))
        torch.testing.assert_close(DeltaNorm(3, 1e-6)(x, gate), gate)

    def test_block_solve_matches_recurrence_across_internal_boundaries(self):
        import torch
        from myvllm.models.qwen4_decoder import load_qwen4_gdn_layer

        gdn = load_qwen4_gdn_layer(self.path, 0).linear_attn.float()
        rule = gdn.kernels
        x = torch.randn(197, 8, generator=torch.Generator().manual_seed(14))
        with torch.inference_mode():
            gdn.kernels = None
            expected, target = gdn(x, None, None)
            gdn.kernels = rule
            state, rows, start = None, [], 0
            # Cold single token, full 64, two blocks plus padding, then cached decode.
            for size in (1, 64, 131, 1):
                part, state = gdn(x[start:start + size], None, state)
                rows.append(part)
                start += size
            torch.testing.assert_close(torch.cat(rows), expected, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(state.memory, target.memory, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(state.history, target.history)
