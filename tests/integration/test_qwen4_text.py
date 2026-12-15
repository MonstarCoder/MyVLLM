from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(all(importlib.util.find_spec(n) for n in ("torch", "safetensors")), "install model extra")
class Qwen4TextTest(unittest.TestCase):
    def setUp(self):
        import torch
        from safetensors.torch import save_file

        from myvllm.models.qwen4_moe import Qwen4MoE
        from myvllm.models.qwen4_ple import Qwen4PLE
        from myvllm.models.qwen4_qsa import Qwen4SparseAttention
        from myvllm.models.qwen4_residual import Qwen4GatedResidual
        from myvllm.models.qwen4_text import load_qwen4_text
        from myvllm.models.qwen_text import GatedDeltaNet

        cfg = SimpleNamespace(
            model_type="qwen4_moe_text", num_hidden_layers=4, hidden_size=8, hc_count=2, hc_lowrank=4,
            layer_types=["linear_attention", "full_attention"] * 2, vocab_size=32, max_position_embeddings=128,
            hidden_act="silu", rms_norm_eps=1e-6, output_gate_type="sigmoid",
            linear_num_key_heads=1, linear_key_head_dim=4, linear_num_value_heads=2, linear_value_head_dim=3,
            linear_conv_kernel_dim=4, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
            attention_bias=False, indexer_compress_ratio=2, indexer_budget=4, indexer_head_dim=4,
            indexer_n_heads=2, indexer_kv_heads=1, rope_parameters=dict(rope_type="default", rope_theta=10000),
            num_experts=3, num_experts_per_tok=2, moe_intermediate_size=6, shared_expert_intermediate_size=4,
            ple_layer_ids=[1], eos_token_id=9, ngram_size=3, heads_per_ngram=1, ple_conv_kernel_size=2,
            ple_embed_dim=4, make_ngram_vocab_size_divisible_by=1, split_ngram_parts=1)
        rng = torch.Generator().manual_seed(11)
        weights = {}

        def add(name, module):
            for key, tensor in module.state_dict().items():
                value = torch.randn(tensor.shape, generator=rng) * .2
                if tensor.dtype == torch.float8_e4m3fn:
                    value = (value * 8).to(tensor.dtype)
                elif key.endswith("weight_scale_inv"):
                    value.fill_(.125)
                else:
                    value = value.bfloat16()
                weights[name + "." + key] = value

        root = "model.language_model."
        add(root + "embed_tokens", torch.nn.Embedding(32, 8))
        add(root + "hyper_connection_mixer", Qwen4GatedResidual(8, 2, 4, 1e-6, output_mixer=True))
        add("lm_head", torch.nn.Linear(8, 32, bias=False))
        for i, kind in enumerate(cfg.layer_types):
            prefix = root + f"layers.{i}."
            if kind == "linear_attention":
                add(prefix + "linear_attn", GatedDeltaNet(cfg))
            else:
                add(prefix + "self_attn", Qwen4SparseAttention(cfg))
            for stage in ("attn", "mlp"):
                add(prefix + stage + "_hyper_connection", Qwen4GatedResidual(8, 2, 4, 1e-6))
            add(prefix + "mlp", Qwen4MoE(cfg, fp8=True))
        add(root + "layers.0.ple", Qwen4PLE(cfg))
        table = root + "layers.0.ple.ple_embedding."
        weights.update({
            table + "layer_multipliers": torch.tensor([3, 5, 7]),
            table + "ngram_heads_offsets": torch.tensor([0, 7]),
            table + "ngram_heads_vocab_sizes": torch.tensor([7, 11]),
            table + "ngram_embedding.shard_0.weight": torch.randn(18, 2, generator=rng).to(torch.float8_e4m3fn),
            table + "ngram_embedding.weight_scale": torch.tensor([.5], dtype=torch.bfloat16),
        })
        config = dict(text_config=vars(cfg), quantization_config=dict(
            quant_method="fp8", weight_block_size=[128, 128], activation_scheme="dynamic"))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        (self.path / "config.json").write_text(json.dumps(config))
        save_file(weights, self.path / "checkpoint.safetensors")
        self.model = load_qwen4_text(self.path)
        self.tokens = (3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5)

    def test_logits_whole_chunk_decode_and_sparse_boundary(self):
        import torch
        from myvllm.cache.paged_kv import PagedKVCache

        def run(plan):
            cache = PagedKVCache(self.model, num_blocks=4, block_size=3)
            rows, states, start = [], (), 0
            for size in plan:
                end = start + size
                with cache.reserve(0, start, size, ()) as views:
                    hidden, states = self.model(torch.tensor(self.tokens[start:end]), start, states, views)
                    rows.append(self.model.lm_head(hidden))
                self.assertEqual(states[1].length, end)
                self.assertEqual(states[3].length, end)
                self.assertEqual(states[0].ple.token_history.tolist(), list(self.tokens[end-2:end]))
                start = end
            return torch.cat(rows)

        expected = run([11])
        self.assertEqual(expected.shape, (11, 32))
        self.assertEqual(expected.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(expected).all())
        self.assertFalse(torch.equal(expected[0], expected[1]))
        torch.testing.assert_close(run([2, 3, 1, 3, 1, 1]), expected)

    def test_batched_and_tokenwise_match_single_token_calls_including_sparse_state(self):
        import torch
        from myvllm.cache.paged_kv import PagedKVCache
        from myvllm.models.qwen4_text import load_qwen4_text

        def run(model, plan):
            cache = PagedKVCache(model, num_blocks=5, block_size=3)
            states, start = (), 0
            hidden, logits = [], []
            for n in plan:
                if start == 2 and n > 1:
                    # A peer takes the next physical page, splitting this append across two runs.
                    with cache.reserve(1, 0, 3, ()):
                        pass
                with cache.reserve(0, start, n, ()) as pages:
                    if start == 2 and n > 1:
                        self.assertEqual(len(pages[1].writes), 2)
                    out, states = model(torch.tensor(self.tokens[start:start+n]), start, states, pages)
                    hidden.append(out)
                    logits.append(model.lm_head(out))
                start += n
            self.assertEqual(start, len(self.tokens))
            values = [torch.cat(hidden), torch.cat(logits), states[0].ple.token_history, states[0].ple.conv_history]
            for i in (0, 2):
                values.extend([states[i].gdn.history, states[i].gdn.memory])
            for i in (1, 3):
                self.assertEqual(states[i].length, start)
                groups, tail = divmod(start, 2)
                values.extend([states[i].group_keys[:groups], states[i].tail[:tail]])
                runs = pages[i].prefix + pages[i].writes
                for data in (pages[i].keys, pages[i].values):
                    values.append(torch.cat([data[slot:slot+count] for slot, count in runs]))
            return values

        native = load_qwen4_text(self.path, native=True)
        expected = run(native, [1] * len(self.tokens))
        for model in (self.model, load_qwen4_text(self.path, tokenwise=True)):
            for plan in ([11], [2, 3, 1, 3, 1, 1], [5, 6], [8, 3]):
                with self.subTest(plan=plan, tokenwise=model.tokenwise):
                    torch.testing.assert_close(run(model, plan), expected, rtol=0, atol=0)

    def test_batched_prefill_reuses_each_active_fp8_expert_with_single_row_projections(self):
        import torch
        from contextlib import ExitStack
        from torch.nn import functional as F
        from myvllm.cache.paged_kv import PagedKVCache
        from myvllm.models.qwen4_text import load_qwen4_text

        cache = PagedKVCache(self.model, num_blocks=4, block_size=3)
        calls = {}

        def record(module, args):
            self.assertNotIn(module, calls)
            calls[module] = len(args[0])

        with ExitStack() as hooks:
            for layer in self.model.layers:
                for expert in layer.mlp.experts.children():
                    for projection in (expert.gate_proj, expert.up_proj, expert.down_proj):
                        hooks.enter_context(projection.register_forward_pre_hook(record))
            with cache.reserve(0, 0, len(self.tokens), ()) as pages:
                with patch.object(F, "linear", wraps=F.linear) as project:
                    output, _ = self.model(torch.tensor(self.tokens), 0, (), pages)
                    self.model.lm_head(output)
                self.assertTrue(project.called)
                for call in project.call_args_list:
                    self.assertEqual(call.args[0].shape[0], 1)
        for layer in self.model.layers:
            total = 0
            for expert in layer.mlp.experts.children():
                count = calls.get(expert.gate_proj, 0)
                self.assertEqual(calls.get(expert.up_proj, 0), count)
                self.assertEqual(calls.get(expert.down_proj, 0), count)
                total += count
            self.assertEqual(total, layer.mlp.top_k * len(self.tokens))
        self.assertTrue(any(count > 1 for count in calls.values()))
        with self.assertRaisesRegex(ValueError, "execution mode"):
            load_qwen4_text(self.path, native=True, tokenwise=True)

    def test_gdn_preserves_single_step_shapes_across_block_boundary(self):
        import torch
        from myvllm.models.qwen4_decoder import load_qwen4_gdn_layer

        rng = torch.Generator().manual_seed(17)
        x = torch.randn(69, 16, generator=rng).bfloat16()
        ids = torch.randint(0, 32, (69,), generator=rng)

        def run(layer, plan):
            rows, state, start = [], None, 0
            for size in plan:
                prefix = state.gdn.memory.clone() if state else None
                end = start + size
                output, new_state = layer(x[start:end], ids[start:end], state)
                if state:
                    self.assertTrue(torch.equal(prefix, state.gdn.memory))
                state, start = new_state, end
                rows.append(output)
            return torch.cat(rows), state.gdn.memory, state.gdn.history

        expected = run(load_qwen4_gdn_layer(self.path, 0), [1] * len(x))
        layer = self.model.layers[0]
        for plan in ([69], [1, 64, 4], [63, 2, 4]):
            sizes = []
            with layer.linear_attn.register_forward_pre_hook(lambda m, args: sizes.append(len(args[0]))):
                actual = run(layer, plan)
            self.assertEqual(sizes, [1] * len(x))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_tokenwise_failure_in_middle_of_chunk_rolls_back_entire_reservation(self):
        import torch
        from myvllm import BatchItem, Phase
        from myvllm.models.qwen4_text import load_qwen4_text
        from myvllm.qwen4_runner import Qwen4Runner

        model = load_qwen4_text(self.path, tokenwise=True)
        runner = Qwen4Runner(model, kv_blocks=5, block_size=2)
        fresh = Qwen4Runner(model, kv_blocks=5, block_size=2)

        def batch(start, end):
            return (BatchItem(0, Phase.PREFILL, start, self.tokens[start:end], end == 8),)

        for start, end in ((0, 4), (4, 5)):
            runner.execute(batch(start, end))
            fresh.execute(batch(start, end))
        before = runner.paged_kv.pool.num_free_blocks
        prefix = runner._requests[0][1][3]
        tail = prefix.tail.clone()
        calls = 0

        def fail_second(module, args, output):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("second row failed")

        with model.layers[3].register_forward_hook(fail_second), self.assertRaisesRegex(RuntimeError, "second row"):
            runner.execute(batch(5, 8))
        self.assertEqual(runner.paged_kv.pool.num_free_blocks, before)
        self.assertEqual(prefix.length, 5)
        self.assertTrue(torch.equal(prefix.tail, tail))
        with patch.object(runner.paged_kv, "reserve", wraps=runner.paged_kv.reserve) as reserve, \
                patch.object(model.lm_head, "forward", wraps=model.lm_head.forward) as project:
            result = runner.execute(batch(5, 8))
            reserve.assert_called_once_with(0, 5, 3, ())
            project.assert_called_once()
        self.assertEqual(result, fresh.execute(batch(5, 8)))
        torch.testing.assert_close(runner._requests[0][1][3].group_keys, fresh._requests[0][1][3].group_keys,
                                   rtol=0, atol=0)

    def test_missing_or_swapped_continuation_state_rejected(self):
        import torch
        from myvllm.cache.paged_kv import PagedKVCache

        cache = PagedKVCache(self.model, num_blocks=2, block_size=2)
        with cache.reserve(0, 0, 2, ()) as pages:
            _, states = self.model(torch.tensor(self.tokens[:2]), 0, (), pages)
        for index, invalid in ((0, None), (1, states[0]), (2, states[1])):
            broken = states[:index] + (invalid,) + states[index + 1:]
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, f"state at layer {index}"):
                with cache.reserve(0, 2, 1, ()) as pages:
                    self.model(torch.tensor(self.tokens[2:3]), 2, broken, pages)
            self.assertEqual(cache.pool.num_free_blocks, 1)

    def test_late_failure_preserves_peer_and_rng_then_retry(self):
        import torch
        from myvllm import BatchItem, Phase
        from myvllm.qwen4_runner import Qwen4Runner
        from myvllm.sampling.params import SamplingParams

        runner = Qwen4Runner(self.model, kv_blocks=10, block_size=2)
        fresh = Qwen4Runner(self.model, kv_blocks=10, block_size=2)
        params = SamplingParams(temperature=.7, seed=37)

        def batch(start, end):
            return tuple(BatchItem(i, Phase.PREFILL, start, seq[start:end], True, params)
                         for i, seq in enumerate((self.tokens, self.tokens[::-1])))

        # Grow capacity to eight and leave one committed tail row. Appending
        # two rows reuses group storage but must isolate the replacement tail.
        for start, end in ((0, 4), (4, 5)):
            self.assertEqual(runner.execute(batch(start, end)), fresh.execute(batch(start, end)))
        before = runner.paged_kv.pool.num_free_blocks
        previous = runner._requests[0][1][1]
        self.assertGreaterEqual(previous.capacity, 7)
        tail = previous.tail.clone()
        memory = runner._requests[0][1][0].gdn.memory.clone()
        rng = runner._requests[0][2].get_state()
        head = self.model.lm_head
        calls = 0

        def fail_second(module, args, output):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("projection failed")

        with head.register_forward_hook(fail_second):
            with self.assertRaisesRegex(RuntimeError, "projection failed"):
                runner.execute(batch(5, 7))
        self.assertEqual(runner.paged_kv.pool.num_free_blocks, before)
        self.assertEqual(runner._requests[0][1][1].length, 5)
        torch.testing.assert_close(runner._requests[0][1][1].tail, tail, rtol=0, atol=0)
        self.assertTrue(torch.equal(runner._requests[0][1][0].gdn.memory, memory))
        self.assertTrue(torch.equal(runner._requests[0][2].get_state(), rng))
        for start, end in ((5, 6), (6, 8)):
            self.assertEqual(runner.execute(batch(start, end)), fresh.execute(batch(start, end)))
        for i in range(2):
            for j in (1, 3):
                actual = runner._requests[i][1][j]
                expected = fresh._requests[i][1][j]
                torch.testing.assert_close(actual.group_keys[:4], expected.group_keys[:4])
        with self.assertRaisesRegex(ValueError, "position"):
            runner.execute(batch(5, 6))

    def test_engine_cancel_and_reuse(self):
        from myvllm import Engine
        from myvllm.qwen4_runner import Qwen4Runner

        runner = Qwen4Runner(self.model, kv_blocks=8, block_size=2)
        engine = Engine(runner, token_budget=4, prefill_chunk_size=2)
        first = engine.add_request(self.tokens[:6], max_new_tokens=2)
        second = engine.add_request(self.tokens[2:8], max_new_tokens=2)
        with patch.object(self.model.lm_head, "forward", side_effect=AssertionError("early projection")):
            self.assertEqual(engine.step(), [])
        self.assertTrue(engine.cancel_request(first))
        self.assertNotIn(first, runner._requests)
        rows = []
        while engine.has_requests:
            rows.extend(engine.step())
        self.assertEqual([event.request_id for event in rows], [second, second])
        engine.add_request(self.tokens[2:8], max_new_tokens=2)
        replay = []
        while engine.has_requests:
            replay.extend(event.token_id for event in engine.step())
        self.assertEqual([event.token_id for event in rows], replay)
        self.assertFalse(runner._requests)
        self.assertEqual(runner.paged_kv.pool.num_free_blocks, 8)

    def save_tokenizer(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        backend = Tokenizer(models.WordLevel({str(i): i for i in range(30)}, unk_token="0"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="9")
        tokenizer.chat_template = "{% for m in messages %}{{ m.content }} {% endfor %}1"
        tokenizer.save_pretrained(self.path / "tokenizer-compat")
        (self.path / "generation_config.json").write_text(json.dumps({"eos_token_id": [9, 8]}))

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "install model extra")
    def test_completion_and_chat_use_compat_tokenizer_and_checkpoint_eos(self):
        from myvllm import chat, generate

        self.save_tokenizer()
        for flags in ([], ["--qwen4-tokenwise"]):
            with self.subTest(flags=flags):
                args = ["generate", str(self.path), "3 1 4", "--prefill-chunk-size", "2", "--max-new-tokens", "4"]
                output = StringIO()
                with patch("sys.argv", args + flags), redirect_stdout(output), \
                        patch("torch.cuda.is_available", return_value=True), \
                        patch("myvllm.sampling.sampler.Sampler.sample", side_effect=[2, 8]) as sample:
                    generate.main()
                self.assertEqual(output.getvalue().strip(), "2 8")
                self.assertEqual(sample.call_args.args[0].shape, (30,))

                args = ["chat", str(self.path), "--max-new-tokens", "4"]
                with patch("sys.argv", args + flags), patch.object(chat, "console") as console:
                    chat.main()
                session = console.call_args.args[0]
                self.assertEqual(session.engine._runner.model.tokenwise, bool(flags))
                self.assertEqual(session.context_limit, 128)
                with patch("myvllm.sampling.sampler.Sampler.sample", side_effect=[2, 8, 3, 8]):
                    self.assertEqual(session.reply("3 1"), "2 8")
                    self.assertEqual(session.reply("4"), "3 8")
                self.assertFalse(session.engine.has_requests)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "install model extra")
    def test_unsupported_modes_rejected_before_load(self):
        from myvllm import generate

        for flags in (["--device", "cuda"], ["--kv-cache", "contiguous"], ["--draft-tokens", "1"],
                      ["--overlap-scheduling"], ["--decode-graph-buckets", "1"]):
            with self.subTest(flags=flags), patch("sys.argv", ["generate", str(self.path), "3", *flags]), \
                    redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                generate.main()
            self.assertIn("Qwen4", errors.getvalue())

        (self.path / "config.json").write_text(json.dumps({"model_type": "qwen3_5_text"}))
        with patch("sys.argv", ["generate", str(self.path), "3", "--qwen4-tokenwise"]), \
                redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
            generate.main()
        self.assertIn("--qwen4-tokenwise requires a Qwen4 checkpoint", errors.getvalue())

    @unittest.skipUnless(all(importlib.util.find_spec(n) for n in ("transformers", "aiohttp")), "install serve extra")
    def test_http_model_id_and_chat_completion(self):
        import asyncio
        from aiohttp.test_utils import TestClient, TestServer
        from myvllm import serve

        self.save_tokenizer()

        async def request(app):
            async with TestClient(TestServer(app)) as client:
                models = await (await client.get("/v1/models")).json()
                self.assertEqual(models["data"][0]["id"], "Qwen4-35B-A3B")
                body = {"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": "3 1 4"}],
                        "max_tokens": 2}
                response = await client.post("/v1/chat/completions", json=body)
                self.assertEqual(response.status, 200)
                payload = await response.json()
                self.assertEqual(payload["usage"]["prompt_tokens"], 4)
                self.assertEqual(payload["choices"][0]["message"]["role"], "assistant")

        for flags in ([], ["--qwen4-tokenwise"]):
            with self.subTest(flags=flags):
                args = ["serve", str(self.path), "--token-budget", "2"]
                with patch("sys.argv", args + flags), patch.object(serve.web, "run_app") as run:
                    serve.main()
                asyncio.run(request(run.call_args.args[0]))
