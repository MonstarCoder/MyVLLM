from tests.integration.tiny_model import TinyModelTestCase


class ChunkedPrefillTest(TinyModelTestCase):
    def test_chunk_boundaries_preserve_final_logits_and_next_decode(self):
        import torch
        from myvllm import Engine
        from myvllm.runner import TorchRunner

        prompt = [7, 13, 5, 42, 18, 11, 17, 6, 12, 9, 4]
        with torch.inference_mode():
            first = self.ref(torch.tensor([prompt]), use_cache=False).logits[0, -1]
            next_token = first.argmax().item()
            second = self.ref(torch.tensor([prompt + [next_token]]), use_cache=False).logits[0, -1]
        for size in (1, 3, 4, 8, 20, None):
            with self.subTest(chunk=size):
                runner = TorchRunner(self.model, kv_blocks=4, block_size=4)
                engine = Engine(runner, token_budget=8, prefill_chunk_size=size)
                engine.add_request(prompt, max_new_tokens=2)
                chunk = min(size or 8, 8)
                rows = []
                with self.model.lm_head.register_forward_hook(lambda m, args, out: rows.append(out)):
                    for _ in range((len(prompt) - 1) // chunk):
                        self.assertEqual(engine.step(), [])
                        self.assertEqual(rows, [])
                    event, = engine.step()
                    self.assertEqual(event.token_id, next_token)
                    event, = engine.step()
                    self.assertTrue(event.finished)
                self.assertFalse(engine.has_requests)
                self.assertEqual(len(rows), 2)
                for actual, expected in zip(rows, (first, second)):
                    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)

    def test_prefix_hit_limits_only_uncached_tokens(self):
        import torch
        from myvllm import Engine
        from myvllm.runner import TorchRunner

        runner = TorchRunner(self.model, kv_blocks=8, block_size=2,
                             prefix_interval=4, prefix_cache_entries=2)
        engine = Engine(runner, token_budget=8, prefill_chunk_size=3)
        engine.add_request([7, 8, 9, 3], max_new_tokens=1)
        self.assertEqual(engine.step(), [])
        engine.step()  # Publish the checkpoint at position 4.
        prompt = [7, 8, 9, 3, 11, 5, 6, 2, 19]
        engine.add_request(prompt, max_new_tokens=1)
        spans = []
        with self.model.register_forward_pre_hook(lambda m, args: spans.append((args[1], len(args[0])))):
            self.assertEqual(engine.step(), [])
            self.assertEqual(engine.step(), [])
            event, = engine.step()
        self.assertEqual(spans, [(4, 3), (7, 1), (8, 1)])
        with torch.inference_mode():
            expected = self.ref(torch.tensor([prompt]), use_cache=False).logits[0, -1].argmax().item()
        self.assertEqual(event.token_id, expected)
        self.assertFalse(engine.has_requests)
