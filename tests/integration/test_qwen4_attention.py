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

    def test_dense_bf16_rounding_on_fragmented_prefix_and_multiple_tiles(self):
        import torch
        from myvllm.cache.paged_kv import CPUPageView
        from myvllm.models.qwen4_qsa import _attend_dense

        rng = torch.Generator().manual_seed(421)
        q = torch.randn(259, 4, 8, generator=rng).bfloat16()
        k, v = (torch.randn(262, 2, 8, generator=rng).bfloat16() for _ in range(2))
        keys = k.new_full((272, 2, 8), torch.nan)
        pages = CPUPageView(keys, torch.full_like(keys, torch.nan), ((269, 3),), ((0, 259),))
        pages.keys[-3:] = k[:3]
        pages.values[-3:] = v[:3]
        pages.store(k[3:], v[3:])
        scores = (q.transpose(0, 1) @ k.repeat_interleave(2, 1).permute(1, 2, 0)) * (8 ** -.5)
        scores.masked_fill_(torch.arange(262) > torch.arange(3, 262)[:, None], -torch.inf)
        weights = scores.float().softmax(-1).bfloat16()
        expected = weights @ v.repeat_interleave(2, 1).transpose(0, 1)
        with patch("myvllm.models.qwen4_qsa._MAX_SCORE_ELEMENTS", 256 * 4 * len(k)):
            torch.testing.assert_close(_attend_dense(q, pages), expected.transpose(0, 1), atol=0, rtol=0)

    def test_sparse_rows_in_logical_order_cross_score_tile(self):
        import torch
        from myvllm.cache.paged_kv import CPUPageView
        from myvllm.models.qwen4_qsa import _attend_dense

        # Prefix slots 8,9 precede five new rows. Row 2 drops the first group.
        keys = torch.zeros(10, 1, 2)
        values = torch.full_like(keys, torch.nan)
        pages = CPUPageView(keys, values, ((8, 2),), ((0, 5),))
        values[[8, 9, 0, 1, 2, 3, 4]] = torch.arange(7.)[:, None, None]
        query = torch.zeros(5, 2, 2)
        ids = torch.tensor([[2, 3, 4, -1, -1], [4, 5, 0, 1, -1], [2, 3, 4, 5, 6]], dtype=torch.int32)
        expected = torch.tensor([1., 1.5, 3., 2.5, 4.])[:, None, None].expand_as(query)
        with patch("myvllm.models.qwen4_qsa._MAX_SCORE_ELEMENTS", 3 * 2 * 7):
            torch.testing.assert_close(_attend_dense(query, pages, ids), expected)
        torch.testing.assert_close(_attend_dense(query, pages, ids), expected)

    def test_cached_bf16_decode_matches_eager_head_layout(self):
        import torch
        from myvllm.cache.paged_kv import CPUPageView
        from myvllm.models.qwen4_qsa import _attend_dense

        rng = torch.Generator().manual_seed(37)
        query = torch.randn(1, 16, 256, generator=rng).bfloat16()
        keys, values = (torch.randn(2053, 2, 256, generator=rng).bfloat16() for _ in range(2))
        pages = CPUPageView(keys, values, ((0, 2052),), ((2052, 1),))
        # Omit one complete group, include the new tail, and keep padding masked.
        ids = torch.cat((torch.arange(8, 2053), torch.arange(4), torch.tensor([-1, -1])))[None].int()
        k, v = (buffer.transpose(0, 1).repeat_interleave(8, dim=0) for buffer in (keys, values))
        scores = (query.transpose(0, 1) @ k.mT) / 16
        scores[..., 4:8] = -torch.inf
        expected = scores.float().softmax(-1).bfloat16() @ v
        torch.testing.assert_close(_attend_dense(query, pages, ids), expected.transpose(0, 1), rtol=0, atol=0)
