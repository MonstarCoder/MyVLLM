from myvllm import Engine, SamplingParams
from tests.integration.tiny_model import TinyModelTestCase


class PrefixCacheTest(TinyModelTestCase):
    def make_engine(self, *, entries=3, blocks=12, interval=2, budget=8):
        from myvllm.runner import TorchRunner
        runner = TorchRunner(self.model, kv_blocks=blocks, block_size=2,
                             prefix_cache_entries=entries, prefix_interval=interval)
        return Engine(runner, token_budget=budget), runner

    def generate(self, engine, prompt, outputs=1, params=SamplingParams()):
        """Record only real forward calls, including their logical start positions."""
        calls, tokens = [], []
        def record(model, args, output):
            calls.append((args[1], len(args[0]), output[0]))
        engine.add_request(prompt, max_new_tokens=outputs, sampling_params=params)
        with self.model.register_forward_hook(record):
            while engine.has_requests:
                tokens.extend(e.token_id for e in engine.step())
        return calls, tokens

    def test_fork_partial_hit_and_identical_prompt(self):
        import torch
        engine, _ = self.make_engine(entries=8)
        params = SamplingParams(temperature=0.8, top_k=12, seed=13)
        with torch.inference_mode():
            for prompt, start in [([1, 2, 3, 4, 5, 6], 0), ([1, 2, 3, 4, 7, 8], 4),
                                  ([1, 2, 3, 4, 7, 8], 4), ([1, 2, 9, 4, 7, 8], 2),
                                  ([8, 2, 3, 4, 7, 8], 0)]:
                cold, _ = self.make_engine()
                expected, ids = self.generate(cold, prompt, outputs=3, params=params)
                actual, warm_ids = self.generate(engine, prompt, outputs=3, params=params)
                self.assertEqual(warm_ids, ids)
                self.assertEqual(actual[0][0], start)
                self.assertEqual(sum(n for _, n, _ in expected) - sum(n for _, n, _ in actual), start)
                # Include both decode steps and all suffix positions.
                reference = torch.cat([h for _, _, h in expected])[start:]
                measured = torch.cat([h for _, _, h in actual])
                torch.testing.assert_close(self.model.lm_head(measured), self.model.lm_head(reference))

    def test_lru_and_block_pressure(self):
        for entries, blocks in [(1, 8), (6, 2)]:
            with self.subTest(entries=entries, blocks=blocks):
                engine, _ = self.make_engine(entries=entries, blocks=blocks)
                for prompt, start in [([1, 2, 4], 0), ([1, 2, 5], 2), ([7, 8, 4], 0),
                                      ([7, 8, 5], 2), ([1, 2, 4], 0)]:
                    calls, _ = self.generate(engine, prompt)
                    self.assertEqual(calls[0][0], start)

    def test_live_fork_survives_eviction_and_cancellation(self):
        import torch
        engine, runner = self.make_engine(entries=1, blocks=6, budget=4)
        a = engine.add_request([1, 2, 3, 4, 5], max_new_tokens=1)
        self.assertEqual(engine.step(), [])
        first_block, = runner.paged_kv.pool.block_table(a)
        first_slot = runner.gdn_pool._active[a]
        b = engine.add_request([1, 2, 8, 9, 7], max_new_tokens=1)
        def check_source(model, args, kwargs):
            packed = kwargs["packed"]
            self.assertEqual(args[0][packed.spans[1]].tolist(), [8, 9])
            self.assertIs(packed.sources[1][0], first_slot[0])
        with self.model.register_forward_pre_hook(check_source, with_kwargs=True):
            self.assertEqual(engine.step(), [])  # Both fork, then replace the old checkpoint.
        self.assertEqual(runner.paged_kv.pool.block_table(b)[0], first_block)
        self.assertNotEqual(runner.paged_kv.pool.block_table(a)[1], runner.paged_kv.pool.block_table(b)[1])
        self.assertTrue(engine.cancel_request(a))
        self.assertIsNot(runner.gdn_pool._active[b], first_slot)
        with torch.inference_mode():
            hidden, _ = self.model(torch.tensor([1, 2, 8, 9, 7]))
            self.assertEqual(engine.step()[0].token_id, self.model.lm_head(hidden[-1]).argmax().item())

    def test_failed_warm_batch_can_retry_and_cancel(self):
        engine, runner = self.make_engine()
        self.generate(engine, [2, 3, 5])
        a = engine.add_request([2, 3, 9, 4], max_new_tokens=2)
        b = engine.add_request([2, 3, 1000], max_new_tokens=1)
        count = len(runner.prefix_cache._entries)
        with self.assertRaises(IndexError):
            engine.step()
        self.assertEqual(len(runner.prefix_cache._entries), count)
        self.assertEqual(runner._requests[a][0], 2)
        self.assertEqual(runner.paged_kv.pool.block_table(a), runner.paged_kv.pool.block_table(b))
        self.assertTrue(engine.cancel_request(b))
        got = []
        while engine.has_requests:
            got.extend(e.token_id for e in engine.step())
        cold, _ = self.make_engine()
        self.assertEqual(got, self.generate(cold, [2, 3, 9, 4], outputs=2)[1])

    def test_sparse_checkpoint_and_small_token_budget(self):
        engine, _ = self.make_engine(interval=4, budget=3)
        for prompt, expected in [([1, 2, 3, 4, 5, 6, 7], 0),
                                 ([1, 2, 3, 4, 5, 6, 8], 4),
                                 ([1, 2, 3, 5, 5, 6, 8], 0)]:
            calls, _ = self.generate(engine, prompt)
            self.assertEqual(calls[0][0], expected)

    def test_autocast_has_separate_cache_keys(self):
        import torch
        engine, _ = self.make_engine()
        for enabled, start in [(True, 0), (False, 0), (True, 2)]:
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
                calls, _ = self.generate(engine, [2, 3, 7])
            self.assertEqual(calls[0][0], start)

    def test_hits_refresh_lru_and_identical_single_block_recomputes_logits(self):
        engine, _ = self.make_engine(entries=2)
        for prompt, start in [([1, 2, 9], 0), ([3, 4, 9], 0), ([1, 2, 8], 2),
                              ([5, 6, 9], 0), ([1, 2, 7], 2), ([3, 4, 7], 0),
                              ([3, 4], 0)]:
            calls, _ = self.generate(engine, prompt)
            self.assertEqual(calls[0][0], start)

    def test_retry_after_precision_change_replans_the_hit(self):
        import torch
        from unittest.mock import patch
        engine, runner = self.make_engine()
        self.generate(engine, [1, 2, 5])
        req = engine.add_request([1, 2, 9], max_new_tokens=1)
        with patch.object(self.model, "forward", side_effect=ValueError("injected")), self.assertRaises(ValueError):
            engine.step()
        self.assertEqual(runner._requests[req][0], 2)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertEqual(engine.step(), [])
            events = engine.step()
            cold, _ = self.make_engine()
            self.assertEqual(events[0].token_id, self.generate(cold, [1, 2, 9])[1][0])

    def test_failed_checkpoint_allocation_keeps_generated_result(self):
        from unittest.mock import patch
        engine, runner = self.make_engine()
        with patch("myvllm.cache.prefix._Checkpoint", side_effect=MemoryError):
            _, got = self.generate(engine, [1, 2, 3])
        self.assertEqual(runner.gdn_pool._pins, {})
        self.assertEqual(runner.paged_kv.pool.num_free_blocks, 12)
        calls, repeated = self.generate(engine, [1, 2, 3])
        self.assertEqual(calls[0][0], 0)
        self.assertEqual(got, repeated)

    def test_cuda_restore_noncontiguous_page_table(self):
        import torch
        from myvllm.cache.paged_kv import PagedKVCache
        # Run the device-table metadata path on host tensors without launching a kernel.
        cache = PagedKVCache(self.model, num_blocks=4, block_size=2)
        cache._kernel = object()
        with cache.reserve(0, 0, 2, ()):
            pass
        with cache.reserve(1, 0, 2, ()):
            pass
        with cache.reserve(0, 2, 2, ()):
            pass
        cache.attach(2, cache.pool.block_table(0))
        with cache.reserve(2, 4, 1, ()) as views:
            page = views[1]
            self.assertEqual(page.table.dtype, torch.int32)
            self.assertEqual(page.table.tolist(), [[0, 2, 3]])
            self.assertEqual(page.length.tolist(), [4])
        self.assertEqual(cache.pool.block_table(0), (0, 2))

    def test_cuda_warm_suffix_matches_cold(self):
        from copy import deepcopy
        from importlib.util import find_spec
        import torch
        from myvllm.runner import TorchRunner

        if not torch.cuda.is_available() or find_spec("flash_attn") is None:
            self.skipTest("requires CUDA and FlashAttention-2")
        model = deepcopy(self.model).to(device="cuda", dtype=torch.bfloat16)
        prompt = [7, 11] * 128
        runner = TorchRunner(model, kv_blocks=4, block_size=256, prefix_cache_entries=1)
        engine = Engine(runner, token_budget=256)
        def replay(engine, tokens):
            suffix = []
            def record(module, inputs, output):
                suffix.append((inputs[1], output[0][-1]))
            with model.register_forward_hook(record):
                engine.add_request(tokens, max_new_tokens=1)
                while engine.has_requests:
                    events = engine.step()
            return suffix, events[0].token_id
        with torch.inference_mode():
            replay(engine, prompt + [4])
            warm, got = replay(engine, prompt + [6])
            cold_runner = TorchRunner(model, kv_blocks=4, block_size=256)
            cold, expected = replay(Engine(cold_runner, token_budget=256), prompt + [6])
            self.assertEqual([start for start, _ in warm], [256])
            self.assertEqual(got, expected)
            torch.testing.assert_close(model.lm_head(warm[-1][1]), model.lm_head(cold[-1][1]))

    def test_prepare_allocation_failure_can_retry(self):
        from unittest.mock import patch
        engine, runner = self.make_engine()
        self.generate(engine, [1, 2, 4])
        waiting = engine.add_request([1, 2, 5], max_new_tokens=1)
        for target in ("myvllm.cache.prefix._Prompt", "myvllm.cache.gdn_pool.GDNStatePool.attach"):
            with patch(target, side_effect=MemoryError), self.assertRaises(MemoryError):
                engine.step()
            self.assertNotIn(waiting, runner._requests)
            self.assertNotIn(waiting, runner.gdn_pool._active)
            with self.assertRaises(KeyError):
                runner.paged_kv.pool.block_table(waiting)
        self.assertTrue(engine.step()[0].finished)

    def test_long_prompt_extends_only_new_block_ids(self):
        from unittest.mock import patch
        engine, runner = self.make_engine(entries=1, blocks=12)
        pool = runner.paged_kv.pool
        with patch.object(pool, "block_table", wraps=pool.block_table) as tables:
            self.generate(engine, list(range(21)))
        self.assertEqual([call.args[1] for call in tables.call_args_list], list(range(10)))
        calls, _ = self.generate(engine, list(range(20)) + [30])
        self.assertEqual(calls[0][0], 20)
        self.assertTrue(runner.prefix_cache.evict_oldest())
        self.assertEqual(pool.num_free_blocks, 12)
        self.assertEqual(runner.gdn_pool._pins, {})

    def test_device_oom_evicts_then_retries_once_per_entry(self):
        from unittest.mock import patch
        import torch
        engine, runner = self.make_engine(entries=3)
        self.generate(engine, [1, 2, 3])
        engine.add_request([5, 6, 9], max_new_tokens=1)
        forward = self.model.forward
        def constrained(*args, **kwargs):
            if runner.prefix_cache._entries:
                raise torch.OutOfMemoryError("injected device budget")
            return forward(*args, **kwargs)
        with patch.object(self.model, "forward", side_effect=constrained) as calls:
            self.assertEqual(engine.step(), [])
            self.assertEqual(calls.call_count, 2)
        with patch.object(self.model, "forward", side_effect=torch.OutOfMemoryError), self.assertRaises(torch.OutOfMemoryError):
            engine.step()
        self.assertTrue(engine.step()[0].finished)

    def test_oom_attaching_hit_falls_back_to_cold_prefill(self):
        import torch
        from unittest.mock import patch
        engine, runner = self.make_engine(entries=1)
        _, cold = self.generate(engine, [7, 8, 9])
        with patch.object(runner.paged_kv, "attach", side_effect=torch.OutOfMemoryError) as attach:
            calls, tokens = self.generate(engine, [7, 8, 9])
            self.assertEqual(attach.call_count, 1)
        self.assertEqual(calls[0][0], 0)
        self.assertEqual(tokens, cold)
        runner.prefix_cache.evict_oldest()
        self.assertEqual(runner.paged_kv.pool.num_free_blocks, 12)
