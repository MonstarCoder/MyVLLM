import importlib.util
import tempfile
import unittest
from pathlib import Path

from myvllm import BatchItem, Engine, Phase


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                         ("torch", "transformers", "safetensors")), "install the model extra")
class CPUModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        from safetensors.torch import save_file
        from myvllm.cpu_runner import load_text_model

        torch.manual_seed(42)
        cfg = Qwen3_5TextConfig(
            vocab_size=96, hidden_size=32, intermediate_size=48,
            num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
            pad_token_id=0, eos_token_id=2, tie_word_embeddings=False,
            rope_parameters={"rope_theta": 10000000.0, "rope_type": "default",
                             "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 2]},
        )
        cfg._attn_implementation = "eager"
        cls.ref = Qwen3_5ForCausalLM(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            cfg.save_pretrained(path)
            tensors = {}
            for k, value in cls.ref.state_dict().items():
                key = k.replace("model.", "model.language_model.", 1) if k.startswith("model.") else k
                tensors[key] = value
            tensors["model.visual.unused"] = torch.zeros(1)
            save_file(tensors, path / "tiny.safetensors")
            cls.model = load_text_model(path)

    def test_logits_across_chunks_match_full_reference(self):
        import torch
        tokens = torch.tensor([7, 13, 5, 42, 18, 11, 17])
        with torch.inference_mode():
            expected = self.ref(tokens[None], use_cache=False).logits[0]
            states = ()
            for start, end in [(0, 2), (2, 5), (5, 6), (6, 7)]:
                hidden, states = self.model(tokens[start:end], start, states)
                torch.testing.assert_close(self.model.lm_head(hidden), expected[start:end],
                                           atol=2e-5, rtol=2e-4)
            self.assertEqual(states[0].memory.dtype, torch.float32)
            self.assertEqual(states[1].keys.shape[1], len(tokens))

    def test_engine_isolation_release_and_failed_batch_retry(self):
        from myvllm.cpu_runner import CPURunner
        runner = CPURunner(self.model)
        first = BatchItem(0, Phase.PREFILL, 0, (1, 2), True)
        invalid = BatchItem(1, Phase.DECODE, 4, (6,), True)
        with self.assertRaises(ValueError):
            runner.execute((first, invalid))
        self.assertEqual(runner._requests, {})
        engine = Engine(runner, token_budget=3)
        prompts = [[7, 12], [5, 10, 16]]
        outputs = {}
        for prompt in prompts:
            outputs[engine.add_request(prompt, max_new_tokens=3)] = []
        while engine.has_requests:
            for event in engine.step():
                outputs[event.request_id].append(event.token_id)
        self.assertEqual(runner._requests, {})
        import torch
        with torch.inference_mode():
            for idx, prompt in enumerate(prompts):
                context = list(prompt)
                for token in outputs[idx]:
                    logits = self.ref(torch.tensor([context]), use_cache=False).logits
                    self.assertEqual(token, logits[0, -1].argmax().item())
                    context.append(token)

    def test_tokenizer_vocab_excludes_padding_and_keeps_eos(self):
        import torch
        from unittest.mock import patch
        from myvllm import SamplingParams
        from myvllm.cpu_runner import CPURunner

        runner = CPURunner(self.model, tokenizer_vocab_size=7)
        logits = torch.full((self.model.lm_head.out_features,), -torch.inf)
        logits[6] = 1
        logits[7] = 10
        engine = Engine(runner, token_budget=2, eos_ids=[6])
        for params in (SamplingParams(), SamplingParams(temperature=1, seed=7)):
            engine.add_request([4], max_new_tokens=3, sampling_params=params)
        with patch.object(self.model.lm_head, "forward", return_value=logits):
            events = engine.step()
        self.assertEqual([(e.token_id, e.finished) for e in events], [(6, True), (6, True)])
        self.assertFalse(engine.has_requests)
        self.assertEqual(runner._requests, {})

    def test_sampling_seed_survives_batching_chunking_and_failed_step(self):
        from myvllm import SamplingParams
        from myvllm.cpu_runner import CPURunner
        from myvllm.sampler import Sampler
        from unittest.mock import patch

        params = SamplingParams(temperature=0.8, top_k=12, top_p=0.9, seed=13)

        def run(with_peer):
            runner = CPURunner(self.model)
            engine = Engine(runner, token_budget=2 if with_peer else 8)
            req = engine.add_request([4, 5, 7], max_new_tokens=4, sampling_params=params)
            if with_peer:
                engine.add_request([9], max_new_tokens=4)
                engine.add_request([6], max_new_tokens=4, sampling_params=params)
            tokens = []
            while engine.has_requests:
                if with_peer and len(tokens) == 1:
                    calls = 0

                    def fail_second(*args, **kwargs):
                        nonlocal calls
                        calls += 1
                        if calls == 2:
                            raise ValueError("injected sampling failure")
                        return sample(*args, **kwargs)

                    sample = Sampler.sample
                    with patch.object(Sampler, "sample", side_effect=fail_second):
                        with self.assertRaisesRegex(ValueError, "injected"):
                            engine.step()
                for event in engine.step():
                    if event.request_id == req:
                        tokens.append(event.token_id)
            self.assertEqual(runner._requests, {})
            return tokens

        self.assertEqual(run(True), run(False))

    def test_paged_logits_across_boundaries_isolation_and_reuse(self):
        import torch
        from myvllm.cpu_runner import CPURunner

        paged = CPURunner(self.model, kv_blocks=3, block_size=4)
        contiguous = CPURunner(self.model, kv_cache="contiguous")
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
        from myvllm.cpu_runner import CPURunner

        paged = CPURunner(self.model, kv_blocks=3, block_size=2)
        contiguous = CPURunner(self.model, kv_cache="contiguous")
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
        from myvllm.cpu_runner import CPURunner

        runner = CPURunner(self.model, kv_blocks=1, block_size=2)
        expected = CPURunner(self.model).execute((BatchItem(0, Phase.PREFILL, 0, (7, 9), True),))[0]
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
        from myvllm.paged_kv import PagedKVCache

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
        from myvllm.paged_kv import PagedKVCache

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
        from myvllm.paged_kv import PagedKVCache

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
        from myvllm.paged_kv import CPUPageView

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

    def test_gdn_slots_reused_after_finish_and_cancel(self):
        import torch
        from myvllm.runner import TorchRunner

        with torch.inference_mode():
            for cancel in (False, True):
                with self.subTest(cancel=cancel):
                    runner = TorchRunner(self.model, kv_blocks=8, block_size=4)
                    engine = Engine(runner, token_budget=8)
                    pool = runner.gdn_pool
                    prompts = [[5, 7], [8, 11, 3]]
                    first = engine.add_request(prompts[0], max_new_tokens=4 if cancel else 2)
                    peer = engine.add_request(prompts[1], max_new_tokens=5)
                    contexts = {first: prompts[0].copy(), peer: prompts[1].copy()}
                    # Keep references to the actual output buffers, including ones
                    # immediately released by Engine on the final decode.
                    produced = []

                    def record(model, args, result):
                        produced.append((result[0], result[1][0]))

                    def step(*ids):
                        with self.model.register_forward_hook(record):
                            events = engine.step()
                        self.assertEqual([event.request_id for event in events], list(ids))
                        for event, (hidden, state) in zip(events, produced):
                            whole, reference = self.model(torch.tensor(contexts[event.request_id]))
                            torch.testing.assert_close(self.model.lm_head(hidden),
                                                       self.model.lm_head(whole[-len(hidden):]),
                                                       atol=2e-5, rtol=2e-4)
                            torch.testing.assert_close(state.history, reference[0].history)
                            torch.testing.assert_close(state.memory, reference[0].memory)
                            contexts[event.request_id].append(event.token_id)
                        last = produced[:]
                        produced.clear()
                        return last

                    step(first, peer)
                    (_, released), _ = step(first, peer)
                    if cancel:
                        self.assertTrue(engine.cancel_request(first))
                    self.assertFalse(engine.cancel_request(first))
                    self.assertNotIn(first, pool._active)
                    # Submit C to the runner while B still owns its committed slot.
                    new_id = 9
                    new_tokens = (3, 4)
                    runner.execute((BatchItem(new_id, Phase.PREFILL, 0, new_tokens, False),))
                    reused = pool._active[new_id][0]
                    self.assertEqual(reused.memory.data_ptr(), released.memory.data_ptr())
                    self.assertEqual(reused.history.data_ptr(), released.history.data_ptr())
                    _, fresh = self.model(torch.tensor(new_tokens))
                    torch.testing.assert_close(reused.history, fresh[0].history)
                    torch.testing.assert_close(reused.memory, fresh[0].memory)
                    step(peer)
                    runner.release(new_id)
                    self.assertTrue(engine.cancel_request(peer))
                    self.assertFalse(engine.has_requests)
                    self.assertEqual(pool._active, {})

    def test_dirty_gdn_destination_is_safe_to_retry(self):
        import torch
        from myvllm.runner import TorchRunner

        runner = TorchRunner(self.model, kv_blocks=8, block_size=4)
        def item(req, position, tokens):
            return BatchItem(req, Phase.PREFILL, position, tokens, False)

        with torch.inference_mode():
            runner.execute((item(0, 0, (7, 13)),))
            runner.execute((item(0, 2, (9,)),))
            before = runner.gdn_pool._active[0][0]
            memory, history = before.memory.clone(), before.history.clone()
            with self.assertRaises(IndexError):
                runner.execute((item(0, 3, (1, 2)), item(1, 0, (1000,))))
            self.assertIs(runner.gdn_pool._active[0][0], before)
            self.assertNotIn(1, runner.gdn_pool._active)
            torch.testing.assert_close(before.memory, memory, atol=0, rtol=0)
            torch.testing.assert_close(before.history, history, atol=0, rtol=0)
            runner.execute((item(0, 3, (11, 15)),))
            _, expected = self.model(torch.tensor([7, 13, 9, 11, 15]))
            actual = runner.gdn_pool._active[0][0]
            torch.testing.assert_close(actual.memory, expected[0].memory)
            torch.testing.assert_close(actual.history, expected[0].history)

    def test_duplicate_batch_item_cannot_commit_two_gdn_destinations(self):
        from myvllm.runner import TorchRunner

        runner = TorchRunner(self.model, kv_cache="contiguous")
        item = BatchItem(7, Phase.PREFILL, 0, (5,), False)
        with self.assertRaisesRegex(ValueError, "duplicate request"):
            runner.execute((item, item))
        self.assertEqual(runner.gdn_pool._active, {})
        self.assertEqual(runner._requests, {})
        runner.execute((item,))
        self.assertIs(runner.gdn_pool._active[7][0], runner._requests[7][1][0])

    def test_gdn_slot_reuse_across_autocast_dtypes(self):
        import torch
        from myvllm.runner import TorchRunner

        runner = TorchRunner(self.model, kv_cache="contiguous")
        reference = ()
        with torch.inference_mode():
            for req, pos, ids, autocast in ((0, 0, (3, 7), False),
                                             (1, 0, (9,), True),
                                             (1, 1, (6, 4), False),
                                             (1, 3, (5,), True)):
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                    _, reference = self.model(torch.tensor(ids), pos, reference if pos else ())
                    runner.execute((BatchItem(req, Phase.PREFILL, pos, ids, False),))
                    actual = runner.gdn_pool._active[req][0]
                    torch.testing.assert_close(actual.history, reference[0].history, atol=0, rtol=0)
                    torch.testing.assert_close(actual.memory, reference[0].memory, atol=0, rtol=0)
                if req == 0:
                    runner.release(req)
