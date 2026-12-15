from unittest.mock import Mock

from tests.integration.tiny_model import TinyModelTestCase


class GDNKernelTest(TinyModelTestCase):
    @staticmethod
    def reference_op(*, q, k, v, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel):
        import torch
        assert output_final_state and use_qk_l2norm_in_kernel
        groups = v.shape[2] // k.shape[2]
        q, k = (a.float().repeat_interleave(groups, dim=2) for a in (q, k))
        q, k = (a * (a.square().sum(dim=-1, keepdim=True) + 1e-6).rsqrt() for a in (q, k))
        q = q * k.shape[-1] ** -0.5
        memory = v.new_zeros(1, v.shape[2], k.shape[-1], v.shape[-1], dtype=torch.float32)
        if initial_state is not None:
            memory = initial_state
        rows = []
        for t in range(q.shape[1]):
            decayed = memory * g[:, t, :, None, None].exp()
            estimate = torch.einsum("bhk,bhkv->bhv", k[:, t], decayed)
            update = beta[:, t, :, None] * (v[:, t] - estimate)
            memory = decayed + torch.einsum("bhk,bhv->bhkv", k[:, t], update)
            rows.append(torch.einsum("bhk,bhkv->bhv", q[:, t], memory))
        return torch.stack(rows, dim=1).to(v.dtype), memory

    def exercise(self, model, kernels, atol, rtol):
        import torch
        from copy import deepcopy
        from myvllm.cache.gdn_pool import DeltaState
        with torch.inference_mode():
            eager = model.layers[0].linear_attn
            fast = deepcopy(eager)
            fast.kernels = kernels
            tokens = torch.arange(70, device=model.embed_tokens.weight.device)
            rows = model.embed_tokens(tokens)
            source = expected = None
            for start, end in ((0, 65), (65, 66), (66, 70)):
                pos, x = tokens[start:end], rows[start:end]
                # The four-token verification rejects the last two inputs.
                replays = [[]] if start == 66 else None
                dest = None if source is None else DeltaState(torch.empty_like(source.history),
                                                             torch.empty_like(source.memory))
                old = source.memory.clone() if source is not None else None
                output, next_state = fast(x, pos, source, dest, replays=replays)
                ref, next_ref = eager(x, pos, expected)
                torch.testing.assert_close(output, ref, atol=atol, rtol=rtol)
                torch.testing.assert_close(next_state.memory, next_ref.memory, atol=atol, rtol=rtol)
                self.assertEqual(next_state.memory.dtype, torch.float32)
                if replays:
                    replays[0][0].restore(2)
                    _, next_ref = eager(x[:2], pos[:2], expected)
                    torch.testing.assert_close(next_state.memory, next_ref.memory, atol=atol, rtol=rtol)
                torch.testing.assert_close(next_state.history, next_ref.history, rtol=0, atol=0)
                if source is not None:
                    torch.testing.assert_close(source.memory, old, atol=0, rtol=0)
                source, expected = next_state, next_ref

    def test_dispatch_grouped_heads_and_replay_contract(self):
        from myvllm.models.gdn_kernel import FLAKernels
        chunk, recurrent = (Mock(side_effect=self.reference_op) for _ in range(2))
        self.exercise(self.model, FLAKernels(recurrent, chunk), 2e-6, 1e-5)
        self.assertEqual(chunk.call_count, 1)
        self.assertEqual(recurrent.call_count, 3)
        args = recurrent.call_args.kwargs
        self.assertEqual(args["q"].shape, (1, 2, 2, 8))
        self.assertEqual(args["v"].shape, (1, 2, 4, 8))

    def test_packed_prefix_and_retry_keep_request_state_isolated(self):
        import torch
        from copy import deepcopy
        from unittest.mock import patch
        from myvllm import BatchItem, Phase
        from myvllm.models.gdn_kernel import FLAKernels
        from myvllm.runner import TorchRunner

        fast = deepcopy(self.model)
        kernel = Mock(side_effect=self.reference_op)
        fast.layers[0].linear_attn.kernels = FLAKernels(kernel, kernel)
        runners = [TorchRunner(model, kv_cache="contiguous") for model in (self.model, fast)]
        a = BatchItem(0, Phase.PREFILL, 0, (7, 9, 11), True)
        b = BatchItem(1, Phase.PREFILL, 0, (4, 6), True)
        first, second = (runner.execute((a, b)) for runner in runners)
        self.assertEqual(first, second)
        decode = tuple(BatchItem(req, Phase.DECODE, end, (first[req],), True) for req, end in ((0, 3), (1, 2)))
        before = [runners[1]._requests[req][1][0].memory.clone() for req in (0, 1)]
        calls = 0
        def fail_second(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ArithmeticError("peer failed")
            return self.reference_op(**kwargs)
        with patch.object(kernel, "side_effect", fail_second), self.assertRaisesRegex(ArithmeticError, "peer failed"):
            runners[1].execute(decode)
        for req in (0, 1):
            torch.testing.assert_close(runners[1]._requests[req][1][0].memory, before[req], rtol=0, atol=0)
        self.assertEqual(runners[0].execute(decode), runners[1].execute(decode))
        for req in (0, 1):
            ref, result = (runner._requests[req][1][0] for runner in runners)
            torch.testing.assert_close(result.memory, ref.memory, rtol=1e-5, atol=2e-6)
            torch.testing.assert_close(result.history, ref.history, rtol=0, atol=0)

    def test_cuda_fla_prefill_decode_and_rollback(self):
        import importlib.util
        import torch
        from copy import deepcopy
        from myvllm.models.gdn_kernel import FLAKernels
        if not torch.cuda.is_available() or importlib.util.find_spec("fla") is None:
            self.skipTest("requires CUDA and fla-core 0.6.0")
        self.exercise(deepcopy(self.model).to("cuda", torch.bfloat16), FLAKernels.load(), 0.004, 0.025)

    def test_loader_rejects_fla_on_cpu(self):
        from pathlib import Path
        from myvllm.models.loader import load_text_model
        with self.assertRaisesRegex(ValueError, "CUDA device"):
            load_text_model(Path("."), gdn_backend="fla")
