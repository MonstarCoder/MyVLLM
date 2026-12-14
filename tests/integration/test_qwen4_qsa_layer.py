import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(all(importlib.util.find_spec(n) for n in ("torch", "safetensors")), "install model extra")
class Qwen4QSALayerTest(unittest.TestCase):
    def test_decoder_retries_after_moe_failure_on_fragmented_pages(self):
        import torch
        from safetensors.torch import save_file

        from myvllm.cache.paged_kv import PagedKVCache
        from myvllm.models.qwen4_decoder import load_qwen4_qsa_layer
        from myvllm.models.qwen4_moe import Qwen4MoE
        from myvllm.models.qwen4_qsa import Qwen4SparseAttention
        from myvllm.models.qwen4_residual import Qwen4GatedResidual

        cfg = SimpleNamespace(
            model_type="qwen4_moe_text", layer_types=["linear_attention", "full_attention"],
            num_hidden_layers=2, hidden_size=12, hc_count=2, hc_lowrank=4, rms_norm_eps=1e-6,
            head_dim=4, num_key_value_heads=2, num_attention_heads=4, attention_bias=False,
            indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=4, indexer_budget=4,
            indexer_compress_ratio=2, rope_parameters={"rope_type": "default", "partial_rotary_factor": 0.5,
                                                      "rope_theta": 10000},
            num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8,
            shared_expert_intermediate_size=6, hidden_act="silu")
        rng = torch.Generator().manual_seed(41)
        modules = {"self_attn": Qwen4SparseAttention(cfg), "mlp": Qwen4MoE(cfg)}
        for stage in ("attn", "mlp"):
            modules[stage + "_hyper_connection"] = Qwen4GatedResidual(12, 2, 4, cfg.rms_norm_eps)
        weights = {f"model.language_model.layers.1.{name}.{key}": torch.randn(t.shape, generator=rng) * .25
                   for name, module in modules.items() for key, t in module.named_parameters()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text(json.dumps({"text_config": vars(cfg)}))
            save_file(weights, path / "layer.safetensors")
            with self.assertRaisesRegex(ValueError, "sparse attention layer"):
                load_qwen4_qsa_layer(path, 0)
            layer = load_qwen4_qsa_layer(path, 1)

        x = torch.randn(10, 24, generator=rng)
        angles = torch.arange(len(x))[:, None].expand(-1, 2)
        cos, sin = angles.cos(), angles.sin()
        model = SimpleNamespace(layers=[layer], embed_tokens=layer.self_attn.q_proj)
        cache = PagedKVCache(model, num_blocks=12, block_size=3)

        def append(request, state, rows):
            with cache.reserve(request, state.length, len(rows), ()) as (pages,):
                return layer(rows, state, pages, cos, sin)

        state = layer.self_attn.indexer.new_state(len(x))
        parts = [append(0, state, x[:3])]
        peer = layer.self_attn.indexer.new_state(len(x))
        peer_output = append(1, peer, x[6:9])
        groups = state.group_keys[:1].clone()
        tail = state.tail[:1].clone()
        blocks = cache.pool.block_table(0)
        with patch.object(layer.mlp, "forward", side_effect=RuntimeError("injected MoE failure")):
            with self.assertRaisesRegex(RuntimeError, "injected MoE failure"):
                append(0, state, x[3:9] + 3)
        self.assertEqual(state.length, 3)
        self.assertEqual(cache.pool.block_table(0), blocks)
        torch.testing.assert_close(state.group_keys[:1], groups)
        torch.testing.assert_close(state.tail[:1], tail)
        parts.extend([append(0, state, x[3:9]), append(0, state, x[9:])])
        self.assertNotEqual(cache.pool.slot_at(0, 3), 3)
        fresh = layer.self_attn.indexer.new_state(len(x))
        torch.testing.assert_close(torch.cat(parts), append(2, fresh, x))
        torch.testing.assert_close(state.group_keys[:5], fresh.group_keys[:5])
        peer_last = append(1, peer, x[9:])
        fresh_peer = layer.self_attn.indexer.new_state(len(x))
        torch.testing.assert_close(torch.cat([peer_output, peer_last]), append(3, fresh_peer, x[6:]))
