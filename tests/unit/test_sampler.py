import importlib.util
import unittest
from unittest.mock import patch

from myvllm import SamplingParams


class SamplingParamsTest(unittest.TestCase):
    def test_invalid_parameters(self):
        for values in ({"temperature": -1}, {"temperature": float("inf")},
                       {"temperature": float("nan")}, {"top_k": -2}, {"top_k": 1.5},
                       {"top_p": 0}, {"top_p": 1.01}, {"top_p": float("nan")},
                       {"seed": -1}, {"seed": 2**63}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                SamplingParams(**values)


@unittest.skipUnless(importlib.util.find_spec("torch"), "install torch")
class SamplerTest(unittest.TestCase):
    def test_greedy_and_top_k_one_do_not_draw(self):
        import torch
        from myvllm.sampling.sampler import Sampler
        logits = torch.tensor([-3, 4, 4], dtype=torch.bfloat16)
        with patch("torch.multinomial", side_effect=AssertionError("unexpected draw")):
            for params in (SamplingParams(), SamplingParams(temperature=2, top_k=1)):
                self.assertEqual(Sampler.sample(logits, params), 1)

    def test_filtered_distribution_and_token_mapping(self):
        import torch
        from myvllm.sampling.sampler import Sampler
        # IDs sorted by score: 1, 2, 0. Compare normalized draw weights, not random frequencies.
        logits = torch.tensor([0.1, 0.6, 0.3]).log()
        cases = [
            (SamplingParams(1, top_p=0.8), [2/3, 1/3, 0], 2),
            (SamplingParams(1, top_k=2, top_p=0.65), [1, 0], 1),
            (SamplingParams(1, top_k=99), [0.1, 0.6, 0.3], 2),
            (SamplingParams(2, top_k=-1), (logits / 2).softmax(0).tolist(), 2),
        ]
        for params, distribution, expected_id in cases:
            weights = torch.tensor(distribution, dtype=torch.float32)
            draw = int(weights.nonzero()[-1].item())
            with self.subTest(params=params), patch("torch.multinomial",
                    return_value=torch.tensor([draw])) as multinomial:
                self.assertEqual(Sampler.sample(logits, params), expected_id)
                actual = multinomial.call_args.args[0]
                torch.testing.assert_close(actual / actual.sum(), weights)

    def test_top_p_equal_threshold_ties_and_extreme_temperature(self):
        import torch
        from myvllm.sampling.sampler import Sampler
        logits = torch.tensor([0., -torch.inf, 0., 0., 0.], dtype=torch.bfloat16)
        for temperature in (1., 1e-300, 1e300):
            params = SamplingParams(temperature, top_p=0.5)
            with self.subTest(temperature=temperature), patch("torch.multinomial",
                    return_value=torch.tensor([1])) as draw:
                self.assertEqual(Sampler.sample(logits, params), 2)
                weights = draw.call_args.args[0]
                torch.testing.assert_close(weights / weights.sum(),
                                           torch.tensor([0.5, 0.5, 0., 0., 0.]))

    def test_extreme_scaling_preserves_weights_and_top_k_order(self):
        import torch
        from myvllm.sampling.sampler import Sampler

        for dtype, limit in ((torch.float32, 3e38), (torch.float64, 1e308)):
            with self.subTest(dtype=dtype), patch("torch.multinomial",
                    return_value=torch.tensor([0])) as draw:
                Sampler.sample(torch.tensor([limit, -limit], dtype=dtype), SamplingParams(limit))
                torch.testing.assert_close(draw.call_args.args[0], torch.tensor([1., -1.]).softmax(0))

        with patch("torch.multinomial", return_value=torch.tensor([0])) as draw:
            Sampler.sample(torch.tensor([100000000., 100000008.]), SamplingParams(10, top_p=0.7))
            torch.testing.assert_close(draw.call_args.args[0], torch.tensor([0., -0.8]).softmax(0))

        with patch("torch.multinomial", return_value=torch.tensor([0])):
            token = Sampler.sample(torch.tensor([0., 1., 2.]), SamplingParams(1e300, top_k=2))
            self.assertEqual(token, 2)

    def test_seed_requires_request_generator(self):
        import torch
        from myvllm.sampling.sampler import Sampler

        with self.assertRaisesRegex(ValueError, "generator"):
            Sampler.sample(torch.zeros(2), SamplingParams(temperature=1, seed=7))

    def test_invalid_logit_rows(self):
        import torch
        from myvllm.sampling.sampler import Sampler
        for row in ([], [float("-inf")], [0, float("nan")], [float("inf")]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                Sampler.sample(torch.tensor(row), SamplingParams())
