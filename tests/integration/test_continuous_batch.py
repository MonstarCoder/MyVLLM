from unittest.mock import patch

from myvllm import Engine
from tests.integration.tiny_model import TinyModelTestCase


class ContinuousBatchTest(TinyModelTestCase):
    def test_staggered_trace_and_packed_logits(self):
        import torch
        from myvllm.runner import TorchRunner

        for mode in ("paged", "contiguous"):
            with self.subTest(mode=mode), torch.inference_mode():
                options = dict(kv_blocks=8, block_size=2) if mode == "paged" else {}
                runner = TorchRunner(self.model, kv_cache=mode, **options)
                engine = Engine(runner, token_budget=4)
                contexts = {}
                last_hidden = []
                projection_rows = []
                def observe(model, inputs, kwargs, result):
                    packed = kwargs.get("packed")
                    hidden = result[0]
                    spans = packed.spans if packed else [slice(0, len(hidden))]
                    last_hidden.extend(hidden[span] for span in spans)

                arrivals = [([5, 7, 9], 3), ([1, 3, 5, 7, 9], 2), ([4], 1)]
                for step, (lengths, sampled_ids, blocks, active) in enumerate((
                        ([3], [0], 2, 1), ([1, 3], [0], 4, 2),
                        ([1, 2, 1], [0, 1, 2], 3, 1), ([1], [1], 0, 0))):
                    if step < len(arrivals):
                        prompt, limit = arrivals[step]
                        contexts[engine.add_request(prompt, max_new_tokens=limit)] = prompt.copy()
                    last_hidden.clear()
                    with self.model.register_forward_hook(observe, with_kwargs=True), \
                         self.model.layers[0].mlp.up_proj.register_forward_pre_hook(
                             lambda m, args: projection_rows.append(len(args[0]))):
                        events = engine.step()
                    self.assertEqual([len(h) for h in last_hidden], lengths)
                    self.assertEqual(projection_rows[-1], sum(lengths))
                    self.assertEqual(len(projection_rows), step + 1)
                    self.assertEqual([e.request_id for e in events], sampled_ids)
                    self.assertEqual(len(runner.gdn_pool._active), active)
                    if runner.paged_kv:
                        self.assertEqual(8 - runner.paged_kv.pool.num_free_blocks, blocks)
                    # Compare all rows, including the unfinished second prompt.
                    row_ids = ([0], [0, 1], [0, 1, 2], [1])[step]
                    for req, actual in zip(row_ids, last_hidden):
                        end = 3 if step == 1 and req == 1 else len(contexts[req])
                        expected, _ = self.model(torch.tensor(contexts[req][:end]))
                        torch.testing.assert_close(self.model.lm_head(actual),
                                                   self.model.lm_head(expected[-len(actual):]),
                                                   atol=2e-5, rtol=2e-4)
                    for event in events:
                        expected, _ = self.model(torch.tensor(contexts[event.request_id]))
                        self.assertEqual(event.token_id, self.model.lm_head(expected[-1]).argmax().item())
                        contexts[event.request_id].append(event.token_id)
                self.assertFalse(engine.has_requests)

    def test_busy_pool_defers_arrival_until_page_released(self):
        from myvllm.runner import TorchRunner
        runner = TorchRunner(self.model, kv_blocks=1, block_size=2)
        engine = Engine(runner, token_budget=4)
        a = engine.add_request([7], max_new_tokens=2)
        self.assertEqual(engine.step()[0].request_id, a)
        b = engine.add_request([5], max_new_tokens=1)
        with patch.object(self.model, "forward", wraps=self.model.forward) as calls:
            events = engine.step()
            self.assertEqual(calls.call_count, 1)
        self.assertEqual([(e.request_id, e.finished) for e in events], [(a, True)])
        self.assertNotIn(b, runner.gdn_pool._active)
        self.assertEqual(engine.step()[0].request_id, b)
        self.assertEqual(runner.paged_kv.pool.num_free_blocks, 1)

    def test_waiting_head_allows_already_admitted_owner_to_finish(self):
        from myvllm.runner import TorchRunner
        runner = TorchRunner(self.model, kv_blocks=1, block_size=4)
        engine = Engine(runner, token_budget=2)
        owner = engine.add_request([7], max_new_tokens=3)
        self.assertEqual(engine.step()[0].request_id, owner)
        waiting = engine.add_request([2, 5], max_new_tokens=1)
        self.assertEqual(engine.step()[0].request_id, owner)
        # Waiting now heads the queue. Its KV claim must wait for the owner.
        self.assertEqual(engine.step()[0].request_id, owner)
        self.assertEqual(engine.step()[0].request_id, waiting)
        self.assertEqual(runner.paged_kv.pool.num_free_blocks, 1)

    def test_cuda_mixed_batch_matches_isolated_logits(self):
        import copy
        import importlib.util
        import torch
        from myvllm import BatchItem, Phase
        from myvllm.runner import TorchRunner

        if not torch.cuda.is_available() or not importlib.util.find_spec("flash_attn"):
            self.skipTest("requires CUDA and FlashAttention-2")
        model = copy.deepcopy(self.model).to(device="cuda", dtype=torch.bfloat16)
        runner = TorchRunner(model, block_size=256, kv_blocks=3)
        runner.execute((BatchItem(0, Phase.PREFILL, 0, (5, 7), False),))
        batch = (BatchItem(0, Phase.DECODE, 2, (3,), True),
                 BatchItem(1, Phase.PREFILL, 0, (9, 8, 6), True))
        rows = []
        with model.lm_head.register_forward_hook(lambda m, args, out: rows.append(out)):
            runner.execute(batch)
        self.assertEqual(len(rows), 1)
        with torch.inference_mode():
            for row, seq in zip(rows[0], ([5, 7, 3], [9, 8, 6])):
                h, _ = model(torch.tensor(seq, device="cuda"))
                torch.testing.assert_close(row, model.lm_head(h[-1]), rtol=0.02, atol=0.004)

    def test_waiting_warm_arrival_does_not_pin_out_running_decode(self):
        from myvllm.runner import TorchRunner
        runner = TorchRunner(self.model, kv_blocks=2, block_size=2, prefix_cache_entries=4)
        engine = Engine(runner, token_budget=4)
        engine.add_request([1, 2], max_new_tokens=1)
        engine.step()  # Seed one idle page.
        owner = engine.add_request([7, 8], max_new_tokens=2)
        engine.step()  # The running owner holds the other page.
        warm = engine.add_request([1, 2, 9], max_new_tokens=1)
        self.assertEqual(engine.step()[0].request_id, owner)
        self.assertNotIn(warm, runner._requests)
        while engine.has_requests:
            events = engine.step()
        self.assertEqual(events[0].request_id, warm)

    def test_two_prompts_needing_another_decode_page_finish_under_tight_capacity(self):
        from myvllm.runner import TorchRunner
        runner = TorchRunner(self.model, kv_blocks=2, block_size=2)
        engine = Engine(runner, token_budget=2)
        ids = [engine.add_request(tokens, max_new_tokens=2) for tokens in ([3, 4], [8, 9])]
        served = [engine.step()[0].request_id for _ in range(4)]
        self.assertEqual(served, [ids[0], ids[0], ids[1], ids[1]])
        self.assertFalse(engine.has_requests)
        self.assertEqual(runner.paged_kv.pool.num_free_blocks, 2)

    def test_contiguous_short_request_releases_long_peers_storage(self):
        from myvllm.runner import TorchRunner
        runner = TorchRunner(self.model, kv_cache="contiguous")
        engine = Engine(runner, token_budget=65)
        short = engine.add_request([4], max_new_tokens=2)
        engine.add_request([5] * 64, max_new_tokens=1)
        engine.step()
        cache = runner._requests[short][1][1]
        for tensor in (cache.keys, cache.values):
            self.assertEqual(tensor.untyped_storage().nbytes(), tensor.nbytes)

    def test_cancel_reopens_admission_without_bypassing_the_waiting_head(self):
        from myvllm.runner import TorchRunner
        runner = TorchRunner(self.model, kv_blocks=3, block_size=2)
        engine = Engine(runner, token_budget=6)
        owner = engine.add_request([7, 9], max_new_tokens=3)  # Claim 2.
        engine.step()
        older = engine.add_request([1, 2, 3], max_new_tokens=3)  # Claim 3.
        younger = engine.add_request([4], max_new_tokens=1)  # Claim 1.
        self.assertEqual([e.request_id for e in engine.step()], [owner])
        self.assertTrue(engine.cancel_request(owner))
        with patch.object(self.model, "forward", side_effect=ValueError("injected")), self.assertRaises(ValueError):
            engine.step()
        self.assertEqual([e.request_id for e in engine.step()], [older])
        self.assertNotIn(younger, runner._requests)
        self.assertTrue(engine.cancel_request(older))
        self.assertEqual(engine.step()[0].request_id, younger)
        self.assertFalse(engine.has_requests)
        self.assertEqual(runner.paged_kv.pool.num_free_blocks, 3)
