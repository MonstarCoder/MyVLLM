import random
import unittest
from unittest.mock import Mock

from myvllm import Engine
from myvllm.engine.scheduler import KVCapacity


class TraceRunner:
    kv_capacity = KVCapacity(8, 4)

    def __init__(self):
        self.calls = []
        self.released = []
        self.fail = False

    def execute(self, batch):
        self.calls.append(batch)
        if self.fail:
            self.fail = False
            raise RuntimeError("injected")
        return {i.request_id: (i.token_ids[-1] + i.request_id + 1) % 23 for i in batch if i.sample}

    def execute_with_lookahead(self, batch, prepare):
        prepare()
        return self.execute(batch)

    def release(self, key):
        self.released.append(key)


class OverlapTest(unittest.TestCase):
    def test_plans_and_delivers_same_batches_across_arrivals_eos_and_cancel(self):
        # Identical user operations must produce the same batches, not just the same final text.
        for seed in range(10):
            rng = random.Random(seed)
            runners = [TraceRunner(), TraceRunner()]
            engines = [Engine(r, token_budget=5, eos_ids=(0, 7), prefill_chunk_size=3,
                              overlap_scheduling=bool(i)) for i, r in enumerate(runners)]
            for tick in range(90):
                if tick < 40 and rng.random() < 0.8:
                    tokens = [rng.randrange(17) for _ in range(rng.randint(1, 8))]
                    limit = rng.randint(1, 9)
                    ids = [e.add_request(tokens, max_new_tokens=limit) for e in engines]
                    self.assertEqual(*ids)
                if tick < 40 and rng.random() < 0.25:
                    key = rng.randrange(tick + 1)
                    self.assertEqual(*[e.cancel_request(key) for e in engines])
                self.assertEqual(*[e.step() for e in engines])
            self.assertFalse(any(e.has_requests for e in engines))
            self.assertEqual(runners[0].calls, runners[1].calls)
            self.assertEqual(runners[0].released, runners[1].released)

    def test_failed_execution_discards_preview_and_retries_with_same_positions(self):
        runner = TraceRunner()
        engine = Engine(runner, token_budget=2, overlap_scheduling=True)
        key = engine.add_request([3, 4, 5], max_new_tokens=3)
        engine.step()
        runner.fail = True
        with self.assertRaisesRegex(RuntimeError, "injected"):
            engine.step()
        self.assertIsNone(engine._prepared_batch)
        self.assertEqual(engine.step()[0].token_id, 6)
        self.assertEqual(runner.calls[-1], runner.calls[-2])
        self.assertEqual(engine.step()[0].token_id, 7)
        self.assertTrue(engine.cancel_request(key))
        self.assertFalse(engine.has_requests)

    def test_prefix_and_speculative_workloads_keep_original_execution(self):
        for prefix, draft in ((0, 2), (4, 0)):
            runner = TraceRunner()
            runner.prefix_interval = prefix
            runner.prepare_prefill = Mock(return_value=0)
            runner.execute_with_lookahead = Mock(side_effect=AssertionError("unexpected preview"))
            engine = Engine(runner, token_budget=4, overlap_scheduling=True, draft_tokens=draft)
            engine.add_request([3, 4], max_new_tokens=3)
            while engine.has_requests:
                engine.step()
            runner.execute_with_lookahead.assert_not_called()
