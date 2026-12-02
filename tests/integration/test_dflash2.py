import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from myvllm import Engine, SamplingParams
from tests.integration.tiny_model import TinyModelTestCase


class DFlash2Test(TinyModelTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import torch
        from myvllm.models.dflash2 import DFlash2
        torch.manual_seed(17)
        cls.config = dict(architectures=["DFlash2DraftModel"], hidden_size=32, num_hidden_layers=2,
                          num_target_layers=2, vocab_size=96, intermediate_size=48, head_dim=8,
                          num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6,
                          hidden_act="silu", sliding_window=5, attention_bias=False, is_causal=False,
                          layer_types=["sliding_attention"] * 2, rope_parameters={"rope_type": "default", "rope_theta": 10000},
                          dflash_config=dict(target_layer_ids=[0, 1], block_size=4, mask_token_id=95, conv_kernel_size=2,
                                             conv_group_size=4, selector_top_k=4, selector_rank=8))
        cls.draft = DFlash2(SimpleNamespace(**cls.config)).eval().requires_grad_(False)
        for name, param in cls.draft.named_parameters():
            if name.endswith(("codebook", "base_kernel")):
                torch.nn.init.normal_(param, std=0.2)

    def test_loader_and_target_dimensions(self):
        from safetensors.torch import save_file
        from myvllm.models.dflash2 import load_dflash2
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(self.config))
            weights = self.draft.state_dict()
            save_file(weights, path / "model.safetensors")
            model = load_dflash2(path, self.model)
            self.assertEqual(model.target_layer_ids, (0, 1))
            weights.pop("layers.0.self_attn.k_norm.weight")
            save_file(weights, path / "model.safetensors")
            with self.assertRaisesRegex(RuntimeError, "k_norm"):
                load_dflash2(path, self.model)
            (path / "config.json").write_text(json.dumps(dict(self.config, num_target_layers=3)))
            with self.assertRaisesRegex(ValueError, "target"):
                load_dflash2(path, self.model)

    def test_window_attention_and_cache_budget(self):
        import torch
        from myvllm.cache.paged_kv import cache_block_count
        from myvllm.models.dflash2 import rotary
        attn = self.draft.layers[0].self_attn
        # Six context+query rows exceed the five-position bidirectional window.
        context = torch.randn(3, 32)
        query = torch.randn(3, 32)
        angles = self.draft.angles(query, 8)
        cached = attn.project_kv(context, self.draft.angles(context, 5))
        key, value = attn.project_kv(query, angles)
        keys = torch.cat((cached[0], key)).repeat_interleave(2, dim=1)
        values = torch.cat((cached[1], value)).repeat_interleave(2, dim=1)
        q = rotary(attn.q_norm(attn.q_proj(query).view(3, 4, 8)), angles)
        visible = torch.ones(3, 6, dtype=torch.bool)
        visible[-1, 0] = False
        scores = torch.einsum("ihd,jhd->ihj", q, keys) / 8 ** 0.5
        probs = scores.masked_fill(~visible[:, None], -torch.inf).softmax(-1)
        reference = attn.o_proj(torch.einsum("ihj,jhd->ihd", probs, values).flatten(1))
        torch.testing.assert_close(attn(query, angles, cached, visible), reference)
        per_token = self.draft.cache_budget_per_token()
        self.assertEqual(per_token, 2 * 2 * 2 * 2 * 8 * 4)  # two generations, layers, K/V, heads, dim, FP32
        with patch("os.sysconf", side_effect=[10000, 4096] * 2):
            plain = cache_block_count(self.model, 16, None)
            with_draft = cache_block_count(self.model, 16, None, draft_bytes_per_token=per_token)
        self.assertLess(with_draft, plain)

    def test_rejection_then_next_block_uses_confirmed_target_features(self):
        import torch
        from myvllm.runner import TorchRunner
        prompt = [7, 3, 9, 17, 4, 12]
        with torch.inference_mode():
            transcript = prompt.copy()
            expected = []
            for _ in range(9):
                hidden, _ = self.model(torch.tensor(transcript))
                token = self.model.lm_head(hidden[-1]).argmax().item()
                expected.append(token)
                transcript.append(token)
        for mode in ("paged", "contiguous"):
            kwargs = dict(kv_blocks=12, block_size=2, prefix_cache_entries=2) if mode == "paged" else {}
            runner = TorchRunner(self.model, kv_cache=mode, dflash2=self.draft, **kwargs)
            engine = Engine(runner, token_budget=8, prefill_chunk_size=2, draft_method="dflash2", draft_tokens=3)
            req = engine.add_request(prompt, max_new_tokens=9)
            got = []
            while not got:
                got += [e.token_id for e in engine.step()]
            # First draft matches. Second draft deliberately fails. Only B and C were processed.
            forced = (expected[1], (expected[2] + 1) % 96, 0)
            with patch.object(self.draft, "propose", return_value=forced):
                got.extend(e.token_id for e in engine.step())
            self.assertEqual(got, expected[:3])
            consumed = prompt + got[:-1]
            captured = {0: None, 1: None}
            with torch.inference_mode():
                self.model(torch.tensor(consumed), captured=captured)
                cold = self.draft.extend_context(captured, slice(0, len(consumed)), 0, None)
            for actual_layer, reference_layer in zip(runner._draft_contexts[req], cold):
                for actual, reference in zip(actual_layer, reference_layer):
                    self.assertEqual(len(actual), self.draft.window - 1)
                    torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)
            # Late failure in context publication must leave the old prefix usable.
            old = runner._draft_contexts[req]
            with patch.object(self.draft, "extend_context", side_effect=ValueError("retry")):
                with self.assertRaisesRegex(ValueError, "retry"):
                    engine.step()
            self.assertIs(runner._draft_contexts[req], old)
            while engine.has_requests:
                got.extend(e.token_id for e in engine.step())
            self.assertEqual(got, expected)
            self.assertFalse(runner._draft_contexts)

    def test_packed_requests_budget_and_cancel(self):
        from myvllm.runner import TorchRunner
        def run(width):
            runner = TorchRunner(self.model, kv_blocks=24, block_size=2, dflash2=self.draft)
            engine = Engine(runner, token_budget=5, prefill_chunk_size=2, draft_tokens=width, draft_method="dflash2")
            engine.add_request([1, 2, 3, 4], max_new_tokens=6)
            engine.add_request([5], max_new_tokens=7)
            engine.add_request([8, 4, 6], max_new_tokens=6, sampling_params=SamplingParams(temperature=0.7, seed=42))
            cancelled = engine.add_request([10], max_new_tokens=9)
            out = [[], [], [], []]
            while engine.has_requests:
                events = engine.step()
                for event in events:
                    out[event.request_id].append(event.token_id)
                    if event.request_id == cancelled:
                        engine.cancel_request(cancelled)
            self.assertFalse(runner._draft_contexts)
            self.assertEqual(runner.paged_kv.pool.num_free_blocks, 24)
            return out[:3]
        self.assertEqual(run(3), run(0))
