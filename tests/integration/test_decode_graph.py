from contextlib import nullcontext
from unittest.mock import Mock, patch

from myvllm import BatchItem, Phase
from tests.integration.tiny_model import TinyModelTestCase


class DecodeGraphTest(TinyModelTestCase):
    def test_bucket_selection(self):
        from dataclasses import replace
        from myvllm.models.decode_graph import DecodeGraphs

        graph = DecodeGraphs(self.model, (4, 1, 4))
        row = BatchItem(0, Phase.DECODE, 4, (5,), True)
        for n, size in ((1, 1), (2, 4), (4, 4), (5, None)):
            self.assertEqual(graph.bucket_size([row] * n), size)
        for change in (dict(phase=Phase.PREFILL), dict(token_ids=(5, 6)), dict(sample=False),
                       dict(verifies_draft=True), dict(uses_mtp=True), dict(uses_dflash=True)):
            self.assertIsNone(graph.bucket_size((row, replace(row, **change))))
        self.assertIsNone(graph.select([row]))
        with self.assertRaises(ValueError):
            DecodeGraphs(self.model, (0,))

    def test_capture_oom_joins_side_stream_and_falls_back_once(self):
        import torch
        from myvllm.models.decode_graph import DecodeGraphs

        model, current, side = Mock(), Mock(), Mock()
        model.embed_tokens.weight.device = torch.device("cuda")
        model.embed_tokens.weight.shape = (32, 8)
        layer = Mock()
        layer.feed_forward.side_effect = torch.OutOfMemoryError("warmup")
        model.layers = [layer]
        manager = DecodeGraphs(model, (1,))
        row = BatchItem(0, Phase.DECODE, 3, (5,), True)
        with patch.object(torch.cuda, "current_stream", return_value=current), \
             patch.object(torch.cuda, "Stream", return_value=side), \
             patch.object(torch.cuda, "device", return_value=nullcontext()), \
             patch.object(torch.cuda, "stream", return_value=nullcontext()), \
             patch.object(torch.cuda, "graph_pool_handle"):
            self.assertIsNone(manager.select([row]))
            self.assertIsNone(manager.select([row]))
        side.wait_stream.assert_called_once_with(current)
        current.wait_stream.assert_called_once_with(side)
        layer.feed_forward.assert_called_once()

    def exercise(self, model, emulate_capture, kv_options):
        import torch
        from myvllm.models.decode_graph import DecodeBucket
        from myvllm.runner import TorchRunner

        eager = TorchRunner(model, **kv_options)
        runner = TorchRunner(model, decode_graph_buckets=(1, 4), **kv_options)
        manager = runner.decode_graphs

        def emulate(batch):
            size = manager.bucket_size(batch)
            if size is None:
                return None
            if size not in manager.buckets:
                bucket = object.__new__(DecodeBucket)
                bucket.residual = model.embed_tokens.weight.new_full((size, model.embed_tokens.embedding_dim), torch.nan)
                bucket.segments = {}
                for layer in model.layers:
                    output = torch.empty_like(bucket.residual)
                    replay = Mock(side_effect=lambda l=layer, o=output: o.copy_(l.feed_forward(bucket.residual)))
                    bucket.segments[layer] = Mock(replay=replay), output
                manager.buckets[size] = bucket
            return manager.buckets[size]

        def check(batch):
            # Teacher-forced tokens keep inputs identical at every step.
            self.assertEqual(runner.execute(batch), eager.execute(batch))
            self.assertEqual(runner._requests.keys(), eager._requests.keys())
            for req in runner._requests:
                position, states, _ = runner._requests[req]
                ref_pos, refs, _ = eager._requests[req]
                self.assertEqual(position, ref_pos)
                for state, ref in zip(states, refs):
                    if hasattr(state, "keys"):
                        torch.testing.assert_close(state.keys, ref.keys, atol=0.001, rtol=0.005)
                        torch.testing.assert_close(state.values, ref.values, atol=0.001, rtol=0.005)
                    if hasattr(state, "memory"):
                        torch.testing.assert_close(state.history, ref.history, atol=0.001, rtol=0.005)
                        torch.testing.assert_close(state.memory, ref.memory, atol=0.001, rtol=0.005)
                if runner.paged_kv is not None:
                    cache, reference = runner.paged_kv, eager.paged_kv
                    slots = [cache.pool.slot_at(req, i) for i in range(position)]
                    ref_slots = [reference.pool.slot_at(req, i) for i in range(position)]
                    for buffers, ref_buffers in zip(cache._buffers.values(), reference._buffers.values()):
                        for buf, ref_buf in zip(buffers, ref_buffers):
                            shape = (-1, *buf.shape[-2:])
                            torch.testing.assert_close(buf.reshape(shape)[slots], ref_buf.reshape(shape)[ref_slots],
                                                       atol=0.001, rtol=0.005)
                    self.assertEqual(cache.pool.num_free_blocks, reference.pool.num_free_blocks)

        ctx = patch.object(manager, "select", side_effect=emulate) if emulate_capture else nullcontext()
        with ctx:
            check(tuple(BatchItem(i, Phase.PREFILL, 0, (5, 7 + i), True) for i in range(4)))
            check(tuple(BatchItem(i, Phase.DECODE, 2, (9 + i,), True) for i in range(4)))
            # Row 3 held a live request. Leave that request idle and replay 3 rows.
            check(tuple(BatchItem(i, Phase.DECODE, 3, (11 + i,), True) for i in range(3)))
            check((BatchItem(3, Phase.DECODE, 3, (7,), True),))
            runner.release(1)
            eager.release(1)
            check((BatchItem(4, Phase.PREFILL, 0, (7, 8), True), BatchItem(0, Phase.DECODE, 4, (3,), True)))
            check((BatchItem(4, Phase.DECODE, 2, (6,), True), BatchItem(3, Phase.DECODE, 4, (2,), True)))
        self.assertEqual(manager.replays, 4)
        self.assertEqual(set(manager.buckets), {1, 4})

    def test_padding_isolation_paged_and_mixed_fallback(self):
        self.exercise(self.model, True, dict(kv_blocks=16, block_size=2))

    def test_cuda_capture_and_replay(self):
        from copy import deepcopy
        import torch
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        model = deepcopy(self.model).to("cuda", torch.float32)
        self.exercise(model, False, dict(kv_cache="contiguous"))

    def test_cuda_paged_padding(self):
        from copy import deepcopy
        from importlib.util import find_spec
        import torch
        if not torch.cuda.is_available() or find_spec("flash_attn") is None:
            self.skipTest("requires CUDA and FlashAttention-2")
        self.exercise(deepcopy(self.model).to("cuda", torch.bfloat16), False, dict(kv_blocks=8, block_size=256))
