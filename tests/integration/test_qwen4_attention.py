import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "install the model extra")
class Qwen4AttentionTest(unittest.TestCase):
    def test_gpu_loader_rejected_before_reading_weights(self):
        from myvllm.models.qwen4_qsa import load_qwen4_attention
        with self.assertRaisesRegex(ValueError, "CPU page views"):
            load_qwen4_attention(Path("unused"), 3, device="cuda")

    def test_fragmented_pages_sparse_mask_and_failed_append(self):
        import torch
        from myvllm.cache.paged_kv import PagedKVCache
        from myvllm.models.qwen4_qsa import Qwen4SparseAttention

        torch.manual_seed(39)
        cfg = SimpleNamespace(hidden_size=12, head_dim=4, num_key_value_heads=2, num_attention_heads=4,
                              attention_bias=False, rms_norm_eps=1e-6, indexer_n_heads=2,
                              indexer_kv_heads=1, indexer_head_dim=4, indexer_budget=4,
                              indexer_compress_ratio=2, rope_parameters={"rope_type": "default",
                              "partial_rotary_factor": 0.5, "rope_theta": 10000})
        layer = Qwen4SparseAttention(cfg).eval()
        entry = SimpleNamespace(self_attn=layer, layer_type="full_attention")
        model = SimpleNamespace(embed_tokens=layer.q_proj, layers=[entry])
        cache = PagedKVCache(model, num_blocks=12, block_size=3)
        x = torch.randn(10, cfg.hidden_size)
        positions = torch.arange(len(x))
        angles = positions.float()[:, None].expand(-1, 2)
        cos, sin = angles.cos(), angles.sin()
        state = layer.indexer.new_state(len(x))
        peer_state = layer.indexer.new_state(len(x))

        def append(request, s, tokens):
            with cache.reserve(request, s.length, len(tokens), ()) as (pages,):
                return layer(tokens, s, pages, cos, sin)

        with torch.inference_mode():
            # Dense logical oracle uses the independently tested selector and a causal mask.
            ids = layer.indexer(x, layer.indexer.new_state(len(x)), cos, sin)
            mask = torch.zeros(len(x), len(x), dtype=torch.bool)
            rows, cols = (ids >= 0).nonzero(as_tuple=True)
            mask[rows, ids[rows, cols].long()] = True
            q, k, v, gate = layer._project(x, positions)
            k = k.repeat_interleave(layer.groups, 1)
            v = v.repeat_interleave(layer.groups, 1)
            scores = torch.einsum("thd,shd->ths", q, k) / cfg.head_dim ** 0.5
            weights = scores.masked_fill(~mask[:, None], -torch.inf).softmax(-1)
            ctx = torch.einsum("ths,shd->thd", weights, v)
            expected = layer.o_proj((ctx * gate.sigmoid()).flatten(1))

            parts = [append(0, state, x[:3])]
            with cache.reserve(1, 0, 3, ()) as (peer_pages,):
                layer(x[6:9] + 5, peer_state, peer_pages, cos, sin)
                peer_slots = [cache.pool.slot_at(1, i) for i in range(3)]
                before = [buf[peer_slots].clone() for buf in (peer_pages.keys, peer_pages.values)]
            old_tail = state.tail.clone()
            with self.assertRaisesRegex(RuntimeError, "injected"):
                with patch.object(layer.o_proj, "forward", side_effect=RuntimeError("injected")):
                    append(0, state, x[3:9])
            self.assertEqual(state.length, 3)
            torch.testing.assert_close(state.tail, old_tail)
            self.assertEqual(cache.pool.block_table(0), (0,))
            parts.append(append(0, state, x[3:9]))
            parts.append(append(0, state, x[9:]))
            self.assertNotEqual(cache.pool.slot_at(0, 3), 3)
            torch.testing.assert_close(torch.cat(parts), expected)
            for buf, original in zip((peer_pages.keys, peer_pages.values), before):
                torch.testing.assert_close(buf[peer_slots], original)
