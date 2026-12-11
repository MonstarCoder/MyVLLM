import importlib.util
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "install the model extra")
class QSAIndexerTest(unittest.TestCase):
    def test_causal_groups_tail_and_interleaved_requests(self):
        import torch
        from myvllm.models.qwen4_qsa import QSAIndexer

        cfg = SimpleNamespace(indexer_compress_ratio=2, indexer_budget=2, indexer_n_heads=1,
                              indexer_head_dim=2, indexer_kv_heads=1, hidden_size=2, rms_norm_eps=1e-6)
        indexer = QSAIndexer(cfg)
        with torch.no_grad():
            indexer.index_qk_proj.weight.copy_(torch.eye(2).repeat(2, 1))
        x = torch.tensor([[1., 0], [1., 0], [0., 1], [0., 1], [1., 0], [0., -1], [0., 1]])
        cos, sin = torch.ones_like(x), torch.zeros_like(x)
        expected = [[0], [0, 1], [0, 1, 2], [2, 3], [0, 1, 4], [4, 5], [2, 3, 6]]

        def positions(result):
            return [sorted(row[row >= 0].tolist()) for row in result]

        full = indexer.new_state(7)
        self.assertEqual(positions(indexer(x, full, cos, sin)), expected)
        a, b = indexer.new_state(7), indexer.new_state(2)
        keys_ptr = a.group_keys.data_ptr()
        rows = positions(indexer(x[:1], a, cos, sin))
        indexer(x[2:3], b, cos, sin)
        rows.extend(positions(indexer(x[1:5], a, cos, sin)))
        indexer(x[3:4], b, cos, sin)
        rows.extend(positions(indexer(x[5:6], a, cos, sin)))
        rows.extend(positions(indexer(x[6:], a, cos, sin)))
        self.assertEqual(rows, expected)
        self.assertEqual(a.group_keys.data_ptr(), keys_ptr)
        torch.testing.assert_close(a.group_keys, full.group_keys)
        torch.testing.assert_close(a.tail, full.tail)
        torch.testing.assert_close(b.group_keys[0], full.group_keys[1])
        with self.assertRaisesRegex(ValueError, "capacity"):
            indexer(x[:1], a, cos, sin)
        self.assertEqual(a.length, 7)

    def test_cross_chunk_group_uses_first_position_for_rope(self):
        import torch
        from myvllm.models.qwen4_qsa import QSAIndexer

        cfg = SimpleNamespace(indexer_compress_ratio=4, indexer_budget=4, indexer_n_heads=1,
                              indexer_head_dim=2, indexer_kv_heads=1, hidden_size=2, rms_norm_eps=1e-6)
        indexer = QSAIndexer(cfg)
        with torch.no_grad():
            indexer.index_qk_proj.weight.copy_(torch.eye(2).repeat(2, 1))
        state = indexer.new_state(4)
        x = torch.tensor([[1., 0], [0., 4], [1., 1], [-1., 0]])
        cos = torch.tensor([[0., 0], [1., 1], [1., 1], [1., 1]])
        sin = 1 - cos
        indexer(x[:3], state, cos, sin)
        indexer(x[3:], state, cos, sin)
        mean = x.mean(0)
        normed = mean / (mean.square().mean() + cfg.rms_norm_eps).sqrt()
        expected = torch.stack((-normed[1], normed[0]))
        torch.testing.assert_close(state.group_keys[0], expected)

    def test_equal_scores_keep_earliest_group_across_chunkings(self):
        import torch
        from myvllm.models.qwen4_qsa import QSAIndexer

        cfg = SimpleNamespace(indexer_compress_ratio=2, indexer_budget=2, indexer_n_heads=1,
                              indexer_head_dim=2, indexer_kv_heads=1, hidden_size=2, rms_norm_eps=1e-6)
        indexer = QSAIndexer(cfg)
        x = torch.zeros(12, 2)
        cos, sin = torch.ones_like(x), torch.zeros_like(x)
        full = indexer(x, indexer.new_state(12), cos, sin)
        state = indexer.new_state(12)
        for pos in range(12):
            expected = [0] if pos == 0 else [0, 1]
            if pos >= 2 and pos % 2 == 0:
                expected.append(pos)
            single = indexer(x[pos:pos + 1], state, cos, sin)[0]
            self.assertEqual(single[single >= 0].tolist(), expected)
            self.assertEqual(full[pos][full[pos] >= 0].tolist(), expected)
