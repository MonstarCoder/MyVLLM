from contextlib import nullcontext
from unittest.mock import patch

from myvllm import Engine, SamplingParams
from tests.integration.tiny_model import TinyModelTestCase


class OverlapModelTest(TinyModelTestCase):
    def run_workload(self, model, overlap, force_callback=False, **options):
        from myvllm.runner import TorchRunner
        runner = TorchRunner(model, **options)
        ctx = (patch.object(TorchRunner, "execute_with_lookahead", TorchRunner._execute_with_lookahead)
               if force_callback else nullcontext())
        with ctx:
            engine = Engine(runner, token_budget=5, prefill_chunk_size=2, overlap_scheduling=overlap)
            with patch.object(engine, "_plan_ahead", wraps=engine._plan_ahead) as preview:
                short = engine.add_request([3, 4], max_new_tokens=5,
                                           sampling_params=SamplingParams(temperature=0.8, seed=42))
                engine.add_request([7, 4, 1, 9], max_new_tokens=5)
                outputs = [engine.step()]
                outputs.append(engine.step())
                engine.add_request([4, 3, 5], max_new_tokens=4)
                self.assertTrue(engine.cancel_request(short))
                while engine.has_requests:
                    outputs.append(engine.step())
                self.assertEqual(preview.called, overlap)
        self.assertFalse(runner._requests)
        self.assertFalse(runner.gdn_pool._active)
        if runner.paged_kv is not None:
            self.assertEqual(runner.paged_kv.pool.num_free_blocks, options["kv_blocks"])
        return outputs

    def test_cpu_callback_contract_and_page_release(self):
        options = dict(kv_blocks=12, block_size=2)
        self.assertEqual(self.run_workload(self.model, False, **options),
                         self.run_workload(self.model, True, force_callback=True, **options))

    def test_custom_execute_keeps_its_dispatch_contract(self):
        import torch
        from myvllm.runner import TorchRunner

        class CountingRunner(TorchRunner):
            def execute(self, batch):
                self.calls += 1
                return super().execute(batch)

        runner = CountingRunner(self.model, kv_cache="contiguous")
        with patch.object(runner, "device", torch.device("cuda")):
            engine = Engine(runner, token_budget=8, overlap_scheduling=True)
        runner.calls = 0
        engine.add_request([3, 4], max_new_tokens=2)
        while engine.has_requests:
            engine.step()
        self.assertEqual(runner.calls, 2)

    def test_cuda_real_submission_and_result_attribution(self):
        import torch
        from copy import deepcopy
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        model = deepcopy(self.model).cuda()
        self.assertEqual(self.run_workload(model, False, kv_cache="contiguous"),
                         self.run_workload(model, True, kv_cache="contiguous"))
