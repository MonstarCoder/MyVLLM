import unittest
from unittest.mock import patch

from myvllm import Engine, SamplingParams
from myvllm.engine.ngram import NgramHistory, lookup_bounds
from tests.unit.test_engine import RecordingRunner


class SpeculativeScheduleTest(unittest.TestCase):
    def test_history_indexes_only_known_continuations(self):
        history = NgramHistory((1, 2), 2, 2)
        self.assertEqual(history.propose(4), ())
        history.extend((3, 4, 1, 2))
        self.assertEqual(history.propose(3), (3, 4, 1))
        self.assertEqual(history.propose(1), (3,))
        self.assertEqual(history.propose(0), ())

    def test_longest_match_then_earliest_occurrence(self):
        prompt = (1, 2, 9, 8, 1, 2, 7, 8, 1, 2)
        for lo, hi, expected in ((2, 5, (7, 8)), (2, 2, (9, 8)), (4, 5, ()), (1, 1, (9, 8))):
            with self.subTest(bounds=(lo, hi)):
                self.assertEqual(NgramHistory(prompt, lo, hi).propose(2), expected)

    def test_lookup_configuration(self):
        self.assertEqual(lookup_bounds(None, None), (2, 5))
        self.assertEqual(lookup_bounds(3, None), (3, 3))
        self.assertEqual(lookup_bounds(None, 4), (4, 4))
        for lo, hi in ((0, 3), (5, 4), (-1, None), (True, 3), (2, 3.5)):
            with self.subTest(lo=lo, hi=hi), self.assertRaisesRegex(ValueError, "prompt_lookup"):
                Engine(RecordingRunner(), token_budget=8, prompt_lookup_min=lo, prompt_lookup_max=hi)

    def test_incremental_lookup_matches_exhaustive_search(self):
        from random import Random

        rng = Random(17)
        for lo, hi in ((1, 1), (2, 2), (1, 6), (3, 7), (4, 10000)):
            sequence = []
            indexed = NgramHistory((), lo, hi)
            for _ in range(120):
                chunk = tuple(rng.randrange(4) for _ in range(rng.randrange(1, 4)))
                limit = rng.randrange(6)
                sequence.extend(chunk)
                indexed.extend(chunk)
                expected = ()
                for width in range(min(hi, len(sequence) - 1), lo - 1, -1):
                    suffix = sequence[-width:]
                    start = next((i + width for i in range(len(sequence) - width)
                                  if sequence[i:i + width] == suffix), None)
                    if start is not None:
                        expected = tuple(sequence[start:start + limit])
                        break
                self.assertEqual(indexed.propose(limit), expected)

    def test_wide_repeated_window_uses_linear_scan(self):
        history = NgramHistory((1, 2) * 4000, 2, 20000)
        with patch.object(history, "_linear_lookup", wraps=history._linear_lookup) as scan:
            self.assertEqual(history.propose(3), (1, 2))
            scan.assert_called_once()

    def test_configured_window_changes_runner_draft(self):
        # The first sampled token is 2, completing a suffix of length three.
        prompt = [1, 2, 9, 8, 1, 2, 7, 8, 1]
        for options, expected in (({}, (2, 7, 8)), ({"prompt_lookup_max": 2}, (2, 9, 8)),
                                  ({"prompt_lookup_min": 4}, (2,))):
            runner = RecordingRunner()
            engine = Engine(runner, token_budget=16, draft_tokens=2, **options)
            engine.add_request(prompt, max_new_tokens=4)
            engine.step()

            def capture(batch):
                item, = batch
                self.assertEqual(item.token_ids, expected)
                return {item.request_id: (0,) if item.verifies_draft else 0}

            with patch.object(runner, "execute", side_effect=capture):
                engine.step()

    def test_scheduler_limits_verification_and_emits_each_token(self):
        class CopyRunner(RecordingRunner):
            def execute(self, batch):
                self.batches.append(batch)
                result = {}
                for item in batch:
                    if item.verifies_draft:
                        tokens = item.token_ids[1:] + (4,)
                        for index, token in enumerate(tokens):
                            if token in item.eos_ids:
                                tokens = tokens[:index + 1]
                                break
                        result[item.request_id] = tokens
                    elif item.sample:
                        result[item.request_id] = 2
                return result

        for limit, budget, eos, expected in ((3, 8, (), [2, 3, 4]), (8, 3, (3,), [2, 3])):
            runner = CopyRunner()
            engine = Engine(runner, token_budget=budget, draft_tokens=6, eos_ids=eos)
            engine.add_request([1, 2, 3, 4, 1], max_new_tokens=limit)
            events = []
            while engine.has_requests:
                events.extend(engine.step())
            self.assertEqual([e.token_id for e in events], expected)
            self.assertEqual([e.finished for e in events], [False] * (len(expected) - 1) + [True])
            self.assertTrue(any(i.verifies_draft for b in runner.batches for i in b))
            self.assertTrue(all(sum(len(i.token_ids) for i in b) <= budget for b in runner.batches))

    def test_random_sampling_and_singleton_budget_use_ordinary_decode(self):
        for budget, params in ((8, SamplingParams(temperature=1)), (1, SamplingParams())):
            r = RecordingRunner()
            e = Engine(r, token_budget=budget, draft_tokens=8)
            e.add_request([1, 2, 1], max_new_tokens=4, sampling_params=params)
            while e.has_requests:
                e.step()
            self.assertFalse(any(i.verifies_draft for b in r.batches for i in b))

    def test_bad_runner_result_leaves_host_progress_at_last_commit(self):
        runner = RecordingRunner()
        engine = Engine(runner, token_budget=4)
        req = engine.add_request([1], max_new_tokens=1)
        with patch.object(runner, "execute", return_value={req: (8, 9)}), self.assertRaises(ValueError):
            engine.step()
        event, = engine.step()
        self.assertEqual((event.token_id, event.finished), (2, True))
        self.assertFalse(engine.has_requests)
