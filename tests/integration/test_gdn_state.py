from myvllm import BatchItem, Engine, Phase

from tests.integration.tiny_model import TinyModelTestCase


class GDNStateTest(TinyModelTestCase):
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

                    def record(model, args, kwargs, result):
                        if "packed" in kwargs:
                            for span, states in zip(kwargs["packed"].spans, result[1]):
                                produced.append((result[0][span], states[0]))
                        else:
                            produced.append((result[0], result[1][0]))

                    def step(*ids):
                        with self.model.register_forward_hook(record, with_kwargs=True):
                            events = engine.step()
                        self.assertEqual([event.request_id for event in events], list(ids))
                        self.assertEqual(len(produced), len(events))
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
