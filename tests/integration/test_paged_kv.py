import importlib.util

from myvllm import BatchItem, Engine, Phase

from tests.integration.tiny_model import TinyModelTestCase


class PagedKVTest(TinyModelTestCase):
    def test_paged_logits_across_boundaries_isolation_and_reuse(self):
        import torch
        from myvllm.runner import TorchRunner

        paged = TorchRunner(self.model, kv_blocks=3, block_size=4)
        contiguous = TorchRunner(self.model, kv_cache="contiguous")
        pool = paged.paged_kv.pool

        def run(runner, item):
            captured = []
            def record_hidden(model, args, output):
                captured.append(output[0])
            with self.model.register_forward_hook(record_hidden), torch.inference_mode():
                sampled = runner.execute((item,))
                return sampled, self.model.lm_head(captured[0])

        def compare(request_id, phase, position, tokens, sample=True):
            item = BatchItem(request_id, phase, position, tokens, sample)
            expected_ids, expected = run(contiguous, item)
            ids, actual = run(paged, item)
            self.assertEqual(ids, expected_ids)
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)

        compare(0, Phase.PREFILL, 0, (7, 13, 5), False)
        compare(1, Phase.PREFILL, 0, (1, 2))
        compare(0, Phase.PREFILL, 3, (42,))
        compare(0, Phase.DECODE, 4, (18,))
        self.assertEqual(pool.block_table(0), (0, 2))
        compare(1, Phase.DECODE, 2, (3,))
        for runner in (paged, contiguous):
            runner.release(0)
        compare(2, Phase.PREFILL, 0, (9, 10, 11), False)
        compare(2, Phase.PREFILL, 3, (12, 13, 14))
        compare(1, Phase.DECODE, 3, (4,))
        self.assertEqual(pool.block_table(2), (0, 2))

    def test_paged_batch_failure_restores_slots_gdn_and_rng(self):
        import torch
        from myvllm import SamplingParams
        from myvllm.runner import TorchRunner

        paged = TorchRunner(self.model, kv_blocks=3, block_size=2)
        contiguous = TorchRunner(self.model, kv_cache="contiguous")
        pool = paged.paged_kv.pool
        params = SamplingParams(temperature=0.8, seed=13)
        first = BatchItem(0, Phase.PREFILL, 0, (5,), False, params)
        peer = BatchItem(1, Phase.PREFILL, 0, (8, 9), True, params)
        # Request 0 will consume its tail and one new block. Request 1 then
        # needs a fourth block, after request 0 has written KV and sampled.
        more = BatchItem(0, Phase.PREFILL, 1, (6, 7), True, params)
        overflow = BatchItem(1, Phase.DECODE, 2, (3,), True, params)
        for runner in (paged, contiguous):
            runner.execute((first, peer))
        with self.assertRaises(MemoryError):
            paged.execute((more, overflow))
        self.assertEqual(pool.num_free_blocks, 1)
        self.assertEqual(pool.block_table(0), (0,))
        with self.assertRaises(IndexError):
            pool.slot_at(0, 1)
        # Retry with different tokens, exercising overwrite of dirty tail slots.
        retry = BatchItem(0, Phase.PREFILL, 1, (10, 11), True, params)
        self.assertEqual(paged.execute((retry,)), contiguous.execute((retry,)))
        for runner in (paged, contiguous):
            runner.release(1)
        step = BatchItem(0, Phase.DECODE, 3, (12,), True, params)
        invalid = BatchItem(2, Phase.PREFILL, 0, (1000,), False, params)
        with self.assertRaises(IndexError):
            paged.execute((step, invalid))
        with self.assertRaises(KeyError):
            pool.block_table(2)
        with self.assertRaises(IndexError):
            pool.slot_at(0, 3)
        self.assertEqual(paged.execute((step,)), contiguous.execute((step,)))
        _, (delta, kv), rng = paged._requests[0]
        _, (ref_delta, _), ref_rng = contiguous._requests[0]
        self.assertIsNone(kv)
        torch.testing.assert_close(delta.memory, ref_delta.memory)
        torch.testing.assert_close(delta.history, ref_delta.history)
        self.assertTrue(torch.equal(rng.get_state(), ref_rng.get_state()))

    def test_engine_eos_and_length_release_paged_blocks(self):
        from myvllm.runner import TorchRunner

        runner = TorchRunner(self.model, kv_blocks=1, block_size=2)
        expected = TorchRunner(self.model).execute((BatchItem(0, Phase.PREFILL, 0, (7, 9), True),))[0]
        for eos, limit in (([expected], 5), ([], 1)):
            engine = Engine(runner, token_budget=1, eos_ids=eos)
            engine.add_request([7, 9], max_new_tokens=limit)
            self.assertEqual(engine.step(), [])
            self.assertEqual(runner.paged_kv.pool.num_free_blocks, 0)
            event, = engine.step()
            self.assertEqual((event.token_id, event.finished), (expected, True))
            self.assertEqual(runner.paged_kv.pool.num_free_blocks, 1)

    def test_autocast_paged_logits_match_contiguous(self):
        import torch
        from myvllm.cache.paged_kv import PagedKVCache

        cache = PagedKVCache(self.model, num_blocks=2, block_size=2)
        contiguous = paged = ()
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            for position, ids in ((0, [7, 13]), (2, [5])):
                tokens = torch.tensor(ids)
                expected, contiguous = self.model(tokens, position, contiguous)
                with cache.reserve(0, position, len(ids), paged) as views:
                    actual, paged = self.model(tokens, position, views)
                torch.testing.assert_close(self.model.lm_head(actual), self.model.lm_head(expected),
                                           rtol=0.01, atol=0.002)

    def test_default_capacity_and_cache_release(self):
        from myvllm.runner import TorchRunner

        runner = TorchRunner(self.model, max_cache_tokens=17)
        self.assertEqual(runner.paged_kv.pool.num_free_blocks, 2)
        runner.execute((BatchItem(0, Phase.PREFILL, 0, (7,), False),))
        self.assertEqual(runner.paged_kv.pool.num_free_blocks, 1)
        runner.release(0)
        self.assertEqual(runner.paged_kv._cpu_runs, {})
        self.assertEqual(runner.paged_kv.pool.num_free_blocks, 2)
        with self.assertRaisesRegex(ValueError, "require paged"):
            TorchRunner(self.model, kv_cache="contiguous", kv_blocks=2)

    def test_cuda_kernel_argument_contract_and_table_growth_on_host(self):
        import torch
        from unittest.mock import Mock
        from myvllm.cache.paged_kv import PagedKVCache

        cache = PagedKVCache(self.model, num_blocks=5, block_size=2)
        # Exercise CUDA metadata and call conventions without claiming kernel execution.
        k_buf, v_buf = cache._buffers[1]
        cache._buffers[1] = (k_buf.view(5, 2, 2, 16), v_buf.view(5, 2, 2, 16))
        cache._kernel = Mock(side_effect=lambda query, *args, **kwargs: query)
        q = torch.empty(1, 4, 16)
        k = torch.empty(1, 2, 16)
        with cache.reserve(0, 0, 2, ()):
            pass
        with cache.reserve(1, 0, 2, ()):
            pass
        with self.assertRaises(ArithmeticError), cache.reserve(0, 2, 1, ()) as views:
            self.assertEqual(views[1].table.tolist(), [[0, 2]])
            raise ArithmeticError
        cache.release(1)
        with cache.reserve(0, 2, 1, ()) as views:
            page = views[1]
            self.assertEqual(page.attend(q, k, k).shape, (1, 4, 16))
            args, kwargs = cache._kernel.call_args
            self.assertEqual(args[0].shape, (1, 1, 4, 16))
            self.assertIs(args[1], cache._buffers[1][0])
            self.assertIs(args[2], cache._buffers[1][1])
            self.assertEqual(kwargs['k'].shape, (1, 1, 2, 16))
            self.assertEqual(kwargs['cache_seqlens'].tolist(), [2])
            table = kwargs['block_table']
            self.assertEqual(table.dtype, torch.int32)
            self.assertEqual(table.tolist(), [[0, 2]])
            self.assertTrue(kwargs['causal'])
        with cache.reserve(0, 3, 1, ()) as views:
            self.assertEqual(views[1].table.data_ptr(), table.data_ptr())
        cache.release(0)
        self.assertEqual(cache._gpu_tables, {})

    def test_cuda_flash_attention_cross_page(self):
        import copy
        import torch
        from myvllm.cache.paged_kv import PagedKVCache

        if not torch.cuda.is_available() or not importlib.util.find_spec("flash_attn"):
            self.skipTest("requires CUDA and FlashAttention-2")
        model = copy.deepcopy(self.model).to(device="cuda", dtype=torch.bfloat16)
        cache = PagedKVCache(model, num_blocks=3, block_size=256)
        attn = model.layers[1].self_attn
        tokens = torch.randint(0, 96, (259,), generator=torch.Generator().manual_seed(42)).to("cuda")
        h = model.layers[1].input_layernorm(model.embed_tokens(tokens))
        keys, values = cache._buffers[1]
        reference = None
        with torch.inference_mode():
            for start, end in ((0, 255), (255, 258), (258, 259)):
                if start == 255:
                    with cache.reserve(1, 0, 1, ()):
                        keys[1].fill_(7)
                        values[1].fill_(-7)
                positions = torch.arange(start, end, device="cuda")
                expected, reference = attn(h[start:end], positions, reference)
                with cache.reserve(0, start, end - start, ()) as views:
                    actual, _ = attn(h[start:end], positions, views[1])
                self.assertGreater(expected.abs().max().item(), 0.001)
                torch.testing.assert_close(actual, expected, atol=3e-4, rtol=0.02)
                table = cache.pool.block_table(0)
                for block in range(start // 256, (end - 1) // 256 + 1):
                    first = max(start, block * 256)
                    stop = min(end, (block + 1) * 256)
                    slots = slice(first - block * 256, stop - block * 256)
                    for buffer, ref in ((keys, reference.keys), (values, reference.values)):
                        torch.testing.assert_close(buffer[table[block], slots],
                                                   ref[:, first:stop].transpose(0, 1), atol=0, rtol=0)
        self.assertTrue((keys[1] == 7).all().item())
        self.assertTrue((values[1] == -7).all().item())
        self.assertEqual(cache.pool.block_table(0), (0, 2))

    def test_fragmented_chunk_reuses_grouped_queries(self):
        import torch
        from unittest.mock import patch
        from myvllm.cache.paged_kv import CPUPageView

        q = torch.randn(3, 4, 16)
        k = torch.randn(3, 2, 16)
        v = torch.randn_like(k)
        keys = torch.randn(12, 2, 16)
        values = torch.randn_like(keys)
        page = CPUPageView(keys, values, ((4, 2), (0, 2)), ((10, 2), (7, 1)))
        slots = [4, 5, 0, 1, 10, 11, 7]
        flash = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu
        history_queries = []

        def trace(query, keys, values, *, is_causal=False):
            if not is_causal:
                history_queries.append(query)
            return flash(query, keys, values, is_causal=is_causal)

        with patch.object(torch.ops.aten, "_scaled_dot_product_flash_attention_for_cpu", trace):
            actual = page.attend(q, k, v)
        self.assertEqual(len(history_queries), 2)
        self.assertIs(history_queries[0], history_queries[1])
        torch.testing.assert_close(keys[slots[-3:]], k)
        torch.testing.assert_close(values[slots[-3:]], v)
        cached_keys = keys[slots].transpose(0, 1).repeat_interleave(2, dim=0)
        cached_values = values[slots].transpose(0, 1).repeat_interleave(2, dim=0)
        scores = q.transpose(0, 1) @ cached_keys.transpose(-1, -2) / 4
        future = torch.arange(7) > torch.arange(4, 7)[:, None]
        expected = scores.masked_fill(future, -torch.inf).softmax(-1) @ cached_values
        torch.testing.assert_close(actual, expected.transpose(0, 1))
