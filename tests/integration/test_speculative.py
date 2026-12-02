from unittest.mock import patch

from myvllm import BatchItem, Engine, Phase
from tests.integration.tiny_model import TinyModelTestCase


class SpeculativeTest(TinyModelTestCase):
    prompt = (5, 12, 17)

    def make_runner(self, mode):
        from myvllm.runner import TorchRunner
        opts = dict(kv_blocks=12, block_size=2) if mode == "paged" else {}
        return TorchRunner(self.model, kv_cache=mode, **opts)

    def start(self, runner):
        return runner.execute((BatchItem(0, Phase.PREFILL, 0, self.prompt, True),))[0]

    def step_token(self, runner, position, token):
        return runner.execute((BatchItem(0, Phase.DECODE, position, (token,), True),))[0]

    def compare_state(self, actual, reference, end):
        import torch
        self.assertEqual(actual._requests[0][0], end)
        self.assertEqual(reference._requests[0][0], end)
        a = actual.gdn_pool._active[0][0]
        b = reference.gdn_pool._active[0][0]
        torch.testing.assert_close(a.history, b.history, atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(a.memory, b.memory, atol=2e-5, rtol=2e-4)
        if actual.paged_kv is None:
            a = actual._requests[0][1][1]
            b = reference._requests[0][1][1]
            torch.testing.assert_close(a.keys, b.keys, atol=2e-5, rtol=2e-4)
            torch.testing.assert_close(a.values, b.values, atol=2e-5, rtol=2e-4)
        else:
            a, b = actual.paged_kv, reference.paged_kv
            self.assertEqual(a.pool.num_free_blocks, b.pool.num_free_blocks)
            with self.assertRaises(IndexError):
                a.pool.slot_at(0, end)
            a_ids = [a.pool.slot_at(0, i) for i in range(end)]
            b_ids = [b.pool.slot_at(0, i) for i in range(end)]
            for left, right in zip(a._buffers[1], b._buffers[1]):
                torch.testing.assert_close(left[a_ids], right[b_ids], atol=2e-5, rtol=2e-4)

    def test_verify_one_forward_and_restore_every_boundary(self):
        for mode in ("paged", "contiguous"):
            oracle = self.make_runner(mode)
            seed = self.start(oracle)
            greedy = []
            token = seed
            for i in range(5):
                token = self.step_token(oracle, len(self.prompt) + i, token)
                greedy.append(token)
            for accepted in (0, 1, 2, 3):
                for stop_at_eos in (False, True):
                    with self.subTest(mode=mode, accepted=accepted, eos=stop_at_eos):
                        runner, reference = self.make_runner(mode), self.make_runner(mode)
                        self.start(runner)
                        self.start(reference)
                        draft = greedy[:3]
                        if accepted < len(draft):
                            draft[accepted] = (draft[accepted] + 1) % 96
                        eos = frozenset([greedy[1]]) if stop_at_eos else frozenset()
                        expected = greedy[:accepted + 1]
                        if eos and greedy[1] in expected:
                            expected = expected[:expected.index(greedy[1]) + 1]
                        item = BatchItem(0, Phase.DECODE, 3, (seed, *draft), True, eos_ids=eos, verifies_draft=True)
                        with patch.object(self.model, "forward", wraps=self.model.forward) as calls:
                            self.assertEqual(runner.execute((item,))[0], tuple(expected))
                            self.assertEqual(calls.call_count, 1)
                        token = seed
                        for i, target in enumerate(expected):
                            token = self.step_token(reference, 3 + i, token)
                            self.assertEqual(token, target)
                        end = 3 + len(expected)
                        self.compare_state(runner, reference, end)
                        self.assertEqual(self.step_token(runner, end, token),
                                         self.step_token(reference, end, token))
                        self.compare_state(runner, reference, end + 1)

    def test_mixed_batch_failure_after_rejection_rolls_back(self):
        import torch
        runner, reference = self.make_runner("paged"), self.make_runner("paged")
        seed = self.start(runner)
        self.start(reference)
        target = self.step_token(reference, 3, seed)
        spec = BatchItem(0, Phase.DECODE, 3, (seed, (target + 1) % 96, 5, 7), True, verifies_draft=True)
        peer = BatchItem(1, Phase.PREFILL, 0, (6, 9), True)
        def invalidate_peer(module, args, out):
            out[-1].fill_(torch.nan)
        with self.model.lm_head.register_forward_hook(invalidate_peer), self.assertRaises(ValueError):
            runner.execute((spec, peer))
        self.assertEqual(runner._requests[0][0], 3)
        self.assertNotIn(1, runner._requests)
        self.assertEqual(runner.paged_kv.pool.num_free_blocks, 10)
        self.assertEqual(runner.execute((spec, peer))[0], (target,))
        runner.release(1)
        self.compare_state(runner, reference, 4)

    def test_ordinary_multi_token_decode_preserves_last_row_api(self):
        oracle = self.make_runner("paged")
        seed = self.start(oracle)
        next_token = self.step_token(oracle, 3, seed)
        target = self.step_token(oracle, 4, next_token)
        runner = self.make_runner("paged")
        self.start(runner)
        result = runner.execute((BatchItem(0, Phase.DECODE, 3, (seed, next_token), True),))
        self.assertEqual(result, {0: target})
        self.compare_state(runner, oracle, 5)

    def test_two_greedy_requests_keep_separate_histories_and_release(self):
        import torch
        from myvllm.runner import TorchRunner

        # Force the model's argmax to zero to exercise several real verification
        # steps, including one after attaching an existing prefix checkpoint.
        def constant_logits(module, args, out):
            return torch.zeros_like(out)

        def run(limit):
            runner = TorchRunner(self.model, kv_blocks=16, block_size=2, prefix_cache_entries=2)
            engine = Engine(runner, token_budget=8, draft_tokens=limit)
            traces, tokens = [], {}
            with patch.object(runner, "execute", wraps=runner.execute) as execute:
                for prompt in ([0, 0, 0, 0], [0, 0, 7, 0, 0]):
                    req = engine.add_request(prompt, max_new_tokens=7)
                    tokens[req] = []
                    for event in engine.step():
                        tokens[event.request_id].append(event.token_id)
                while engine.has_requests:
                    for event in engine.step():
                        tokens[event.request_id].append(event.token_id)
                traces = [c.args[0] for c in execute.call_args_list]
            self.assertEqual(runner.gdn_pool._active, {})
            self.assertEqual(runner._requests, {})
            return tokens, traces

        with self.model.lm_head.register_forward_hook(constant_logits):
            expected, _ = run(0)
            actual, traces = run(3)
        self.assertEqual(actual, expected)
        self.assertEqual(actual, {0: [0] * 7, 1: [0] * 7})
        self.assertTrue(any(len(batch) == 2 and any(i.verifies_draft for i in batch) for batch in traces))
        self.assertTrue(any(i.request_id == 1 and i.position == 2 and i.phase is Phase.PREFILL
                            for batch in traces for i in batch))

    def test_cuda_rejection_reuses_trimmed_page_on_next_decode(self):
        import copy
        import importlib.util
        import torch
        from myvllm.runner import TorchRunner

        if not torch.cuda.is_available() or not importlib.util.find_spec("flash_attn"):
            self.skipTest("requires CUDA and FlashAttention-2")
        model = copy.deepcopy(self.model).to(device="cuda", dtype=torch.bfloat16)
        runner, reference = (TorchRunner(model, kv_blocks=2, block_size=256) for _ in range(2))
        prefill = BatchItem(0, Phase.PREFILL, 0, (7,) * 255, True)
        seed = reference.execute((prefill,))[0]
        self.assertEqual(runner.execute((prefill,))[0], seed)
        ordinary = BatchItem(0, Phase.DECODE, 255, (seed,), True)
        target = reference.execute((ordinary,))[0]
        verify = BatchItem(0, Phase.DECODE, 255, (seed, (target + 1) % 96, 4), True, verifies_draft=True)
        self.assertEqual(runner.execute((verify,))[0], (target,))
        self.assertEqual(runner.paged_kv.pool.num_free_blocks, 1)
        next_step = BatchItem(0, Phase.DECODE, 256, (target,), True)
        self.assertEqual(runner.execute((next_step,)), reference.execute((next_step,)))
        self.assertEqual(runner.paged_kv.pool.num_free_blocks, 0)
