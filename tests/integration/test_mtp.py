from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from myvllm import Engine, SamplingParams
from tests.integration.tiny_model import TinyModelTestCase


class NativeMTPTest(TinyModelTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import torch
        from myvllm.models.mtp import NativeMTP
        cls.cfg = cls.ref.config.get_text_config()
        cls.cfg.mtp_num_hidden_layers = 1
        cls.cfg.mtp_use_dedicated_embeddings = False
        torch.manual_seed(31)
        cls.model.mtp = NativeMTP(cls.cfg).eval().requires_grad_(False)

    def test_native_checkpoint_loading_is_opt_in_and_strict(self):
        from safetensors.torch import save_file
        from myvllm.models.loader import load_text_model
        with TemporaryDirectory() as directory:
            path = Path(directory)
            self.cfg.save_pretrained(path)
            weights = {k if k.startswith("mtp.") or k == "lm_head.weight" else "model.language_model." + k: v
                       for k, v in self.model.state_dict().items()}
            save_file(weights, path / "model.safetensors")
            self.assertFalse(hasattr(load_text_model(path), "mtp"))
            loaded = load_text_model(path, load_mtp=True)
            self.assertEqual(set(loaded.mtp.state_dict()), set(self.model.mtp.state_dict()))
            del weights["mtp.fc.weight"]
            save_file(weights, path / "model.safetensors")
            with self.assertRaisesRegex(RuntimeError, "mtp.fc.weight"):
                load_text_model(path, load_mtp=True)

    def test_draft_logits_and_feedback_match_full_sequence_reference(self):
        import torch
        from scripts.compare_mtp_logits import reference_hidden
        prompt = torch.tensor([7, 3, 9, 17])
        with torch.inference_mode():
            target, _ = self.model(prompt)
            seed = self.model.lm_head(target[-1]).argmax().reshape(1)
            ids = torch.cat((prompt[1:], seed))
            hidden, cache = self.model.mtp.extend(target, self.model.embed_tokens(ids), 0, None, predict=True)
            drafts = self.model.mtp.propose(self.model, hidden, cache, len(prompt), 3, 96)
            for step in range(3):
                ref = reference_hidden(self.model, self.cfg, target, ids)[-1:]
                logits = self.model.lm_head(ref)
                if not step:
                    torch.testing.assert_close(self.model.lm_head(hidden), logits, atol=2e-5, rtol=2e-4)
                self.assertEqual(drafts[step], logits.argmax().item())
                target = torch.cat((target, ref))
                ids = torch.cat((ids, logits.argmax().reshape(1)))

    def test_rejection_rebuilds_draft_kv_from_verified_target_rows(self):
        import torch
        from myvllm.runner import TorchRunner
        from scripts.compare_mtp_logits import reference_hidden
        for mode in ("paged", "contiguous"):
            runner = TorchRunner(self.model, kv_cache=mode, **({"block_size": 2, "kv_blocks": 12} if mode == "paged" else {}))
            engine = Engine(runner, token_budget=8, prefill_chunk_size=2, draft_tokens=3, draft_method="mtp")
            prompt = [7, 3, 9, 17]
            req = engine.add_request(prompt, max_new_tokens=8)
            self.assertEqual(engine.step(), [])
            first, = engine.step()
            transcript = prompt + [first.token_id]
            with torch.inference_mode():
                reference_ids = []
                for _ in range(4):
                    hidden, _ = self.model(torch.tensor(transcript + reference_ids))
                    reference_ids.append(self.model.lm_head(hidden[-1]).argmax().item())
                actual_propose = self.model.mtp.propose
                def reject_second(*args):
                    actual_propose(*args)  # Write speculative scratch K/V before injecting a wrong candidate.
                    return (reference_ids[0], (reference_ids[1] + 1) % 96, 15)
                with patch.object(self.model.mtp, "propose", side_effect=reject_second):
                    events = engine.step()
                self.assertEqual([e.token_id for e in events], reference_ids[:2])
                transcript.extend(reference_ids[:2])
                hidden, _ = self.model(torch.tensor(transcript[:-1]))
                expected = reference_hidden(self.model, self.cfg, hidden, torch.tensor(transcript[1:]))[-1:]
                stored, _ = runner._mtp_states[req]
                torch.testing.assert_close(stored, expected, atol=2e-5, rtol=2e-4)
                while engine.has_requests:
                    for event in engine.step():
                        h, _ = self.model(torch.tensor(transcript))
                        self.assertEqual(event.token_id, self.model.lm_head(h[-1]).argmax().item())
                        transcript.append(event.token_id)
            self.assertFalse(runner._mtp_states)

    def test_prefix_hit_requires_shifted_successor_and_retries(self):
        from myvllm.runner import TorchRunner
        runner = TorchRunner(self.model, kv_blocks=16, block_size=2, prefix_cache_entries=8)
        engine = Engine(runner, token_budget=8, draft_tokens=2, draft_method="mtp")
        def generate(prompt, fail=False, max_new_tokens=6):
            req = engine.add_request(prompt, max_new_tokens=max_new_tokens)
            trace, output = [], []
            original = runner.execute
            def observe(batch):
                trace.extend(i.position for i in batch)
                return original(batch)
            with patch.object(runner, "execute", side_effect=observe):
                while engine.has_requests:
                    if fail and req in runner._mtp_states and runner._mtp_states[req][0] is not None:
                        fail = False
                        with patch.object(self.model.mtp, "extend", side_effect=ValueError("injected")):
                            with self.assertRaisesRegex(ValueError, "injected"):
                                engine.step()
                    output.extend(e.token_id for e in engine.step())
            return trace[0], output
        # Populate a target-only checkpoint, then upgrade it with shifted MTP KV.
        generate([7, 3, 9, 17], max_new_tokens=1)
        cold, expected = generate([7, 3, 9, 17])
        warm, actual = generate([7, 3, 9, 17], fail=True)
        self.assertEqual((cold, warm), (0, 2))
        self.assertEqual(actual, expected)
        miss, _ = generate([7, 3, 12, 17])
        self.assertEqual(miss, 0)

    def test_mixed_requests_random_peer_and_cancellation(self):
        from myvllm.runner import TorchRunner
        def run(method):
            runner = TorchRunner(self.model, block_size=2, kv_blocks=32)
            engine = Engine(runner, token_budget=6, draft_tokens=3 if method == "mtp" else 0, draft_method=method)
            results = {}
            for i, prompt in enumerate(([7, 3, 9], [5, 2], [7, 8, 9, 2])):
                params = SamplingParams(temperature=0.8, seed=42) if i == 1 else SamplingParams()
                results[engine.add_request(prompt, max_new_tokens=7, sampling_params=params)] = []
            engine.add_request([1, 2], max_new_tokens=5)
            events = engine.step()
            engine.cancel_request(3)
            for event in events:
                if event.request_id in results:
                    results[event.request_id].append(event.token_id)
            while engine.has_requests:
                for event in engine.step():
                    results[event.request_id].append(event.token_id)
            self.assertFalse(runner._mtp_states)
            self.assertEqual(runner.paged_kv.pool.num_free_blocks, 32)
            return results
        self.assertEqual(run("mtp"), run("ngram"))

    def test_shifted_writes_across_fragmented_pages(self):
        import torch
        from myvllm.cache.paged_kv import CUDAPageView
        # Run the tensor addressing code on the host, with non-contiguous physical pages.
        keys = torch.zeros(3, 2, 1, 2)
        values = torch.zeros_like(keys)
        view = CUDAPageView(keys, values, torch.tensor([[2, 0, 1]], dtype=torch.int32),
                            torch.tensor([0], dtype=torch.int32), None)
        rows = torch.arange(6, dtype=torch.float32).view(3, 1, 2)
        view.span(1, 3).store(rows, rows + 7)
        torch.testing.assert_close(keys[2, 1], rows[0])
        torch.testing.assert_close(keys[0], rows[1:])
        torch.testing.assert_close(values[0], rows[1:] + 7)
        self.assertEqual(values[2, 0].count_nonzero(), 0)
        self.assertEqual(keys[1].count_nonzero(), 0)

    def test_cuda_mtp_paged_matches_contiguous_draft_logits(self):
        import copy
        import importlib.util
        import torch
        from myvllm.runner import TorchRunner
        if not torch.cuda.is_available() or not importlib.util.find_spec("flash_attn"):
            self.skipTest("requires CUDA and FlashAttention-2")
        model = copy.deepcopy(self.model).to(device="cuda", dtype=torch.bfloat16)
        rows = []
        for mode in ("contiguous", "paged"):
            opts = {"block_size": 256, "kv_blocks": 3} if mode == "paged" else {}
            runner = TorchRunner(model, kv_cache=mode, **opts)
            engine = Engine(runner, token_budget=256, draft_method="mtp", draft_tokens=2)
            req = engine.add_request([7, 3] * 128 + [9], max_new_tokens=6)
            self.assertEqual(engine.step(), [])
            engine.step()
            rows.append(model.lm_head(runner._mtp_states[req][0]).float())
            while engine.has_requests:
                engine.step()
            self.assertFalse(runner._mtp_states)
        torch.testing.assert_close(*rows, atol=0.01, rtol=0.02)
