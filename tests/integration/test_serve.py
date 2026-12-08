import asyncio
import importlib.util
import json
import threading
import unittest

from tests.integration.tiny_model import TinyModelTestCase


@unittest.skipUnless(importlib.util.find_spec("aiohttp"), "install the serve extra")
class OnlineGenerationTest(TinyModelTestCase, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from aiohttp.test_utils import TestClient, TestServer
        from tokenizers import Tokenizer, decoders, models
        from myvllm import Engine
        from myvllm.serve import create_app
        from myvllm.runner import TorchRunner

        backend = Tokenizer(models.WordLevel({"<unk>": 0, "<0xE4>": 1, "<0xB8>": 2, "<0xAD>": 3,
                                              **{f"t{i}": i for i in range(4, 96)}}, unk_token="<unk>"))
        backend.decoder = decoders.ByteFallback()

        class TokenizerAdapter:
            backend_tokenizer = backend

            def encode(self, prompt):
                return [4] * len(prompt)

            def apply_chat_template(self, messages, **kwargs):
                return [5, 6]

            def decode(self, ids, **kwargs):
                return backend.decode(ids, skip_special_tokens=True)

        self.runner = TorchRunner(self.model, block_size=2, kv_blocks=16)
        self.engine = Engine(self.runner, token_budget=4, prefill_chunk_size=2)
        self.tokenizer = TokenizerAdapter()
        self.app = create_app(self.engine, self.tokenizer, "tiny", 32, [])
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def test_endpoints_validation_and_stream_bytes(self):
        from unittest.mock import patch
        models = await self.client.get("/v1/models")
        self.assertEqual((await models.json())["data"][0]["id"], "tiny")
        for body in ([], {"prompt": "a", "stream": 1}, {"prompt": "A" * 32, "max_new_tokens": 2}):
            response = await self.client.post("/generate", json=body)
            self.assertEqual(response.status, 400)

        response = await self.client.post("/generate", data=b'{"prompt":"hi"}',
                                          headers={"Content-Type": "application/json; charset=unknown-charset"})
        self.assertEqual(response.status, 400)
        for endpoint, field, value, method in (
            ("/generate", "prompt", chr(0xd800), "encode"),
            ("/v1/chat/completions", "messages", [{"role": "user", "content": chr(0xd800)}], "apply_chat_template"),
        ):
            with patch.object(self.tokenizer, method, side_effect=TypeError("invalid Unicode")):
                response = await self.client.post(endpoint, json={field: value})
            self.assertEqual(response.status, 400)

        messages = [{"role": "user", "content": "ab"}]
        base = {"messages": messages, "max_tokens": 1, "stream_options": {"include_usage": True}}
        invalid = await self.client.post("/v1/chat/completions", json=base)
        self.assertEqual(invalid.status, 400)
        response = await self.client.post("/v1/chat/completions", json={**base, "stream": True})
        frames = (await response.text()).strip().split("\n\n")
        usage = json.loads(frames[-2].removeprefix("data: "))
        self.assertEqual(frames[-1], "data: [DONE]")
        self.assertEqual(usage["choices"], [])
        self.assertEqual(usage["usage"], {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3})
        for path, params in (
            ("/generate", {"prompt": "ab", "max_new_tokens": 3}),
            ("/v1/chat/completions", {"model": "tiny", "messages": [{"role": "user", "content": "ab"}], "max_tokens": 3}),
        ):
            chat = "messages" in params
            for limit, expected in ((3, "中"), (1, "�")):
                params["max_tokens" if chat else "max_new_tokens"] = limit
                with patch("myvllm.runner.Sampler.sample", side_effect=[1, 2, 3][:limit]):
                    plain = await (await self.client.post(path, json=params)).json()
                content = plain["choices"][0]["message"]["content"] if chat else plain["text"]
                self.assertEqual(content, expected)
                with patch("myvllm.runner.Sampler.sample", side_effect=[1, 2, 3][:limit]):
                    response = await self.client.post(path, json={**params, "stream": True})
                    frames = (await response.text()).strip().split("\n\n")
                self.assertEqual(frames.pop(), "data: [DONE]")
                chunks = [json.loads(frame.removeprefix("data: ")) for frame in frames]
                parts = [c["choices"][0]["delta"].get("content", "") if chat else c["text"] for c in chunks]
                self.assertEqual("".join(parts), content)
                last = chunks[-1]["choices"][0] if chat else chunks[-1]
                self.assertEqual(last["finish_reason"], "length")

    async def test_concurrent_clients_share_one_forward_and_keep_their_tokens(self):
        from unittest.mock import patch
        execute = self.runner.execute
        first_step = threading.Event()
        resume = threading.Event()
        batches = []
        def gated(batch):
            batches.append([item.request_id for item in batch])
            if not first_step.is_set():
                first_step.set()
                if not resume.wait(10):
                    raise RuntimeError("timeout waiting for the second request")
            return execute(batch)

        a = {"prompt": "aa", "max_new_tokens": 4}
        b = {"prompt": "b", "max_new_tokens": 2}
        with patch.object(self.runner, "execute", side_effect=gated):
            first = await self.client.post("/generate", json={**a, "stream": True})
            try:
                self.assertTrue(await asyncio.to_thread(first_step.wait, 10))
                second = await self.client.post("/generate", json={**b, "stream": True})
            finally:
                resume.set()
            streams = await asyncio.gather(first.text(), second.text())
        self.assertTrue(any(set(batch) == {0, 1} for batch in batches))
        for body, stream in zip((a, b), streams):
            plain = await (await self.client.post("/generate", json=body)).json()
            parts = [json.loads(line[6:])["text"] for line in stream.splitlines()
                     if line.startswith("data: ") and line != "data: [DONE]"]
            self.assertEqual("".join(parts), plain["text"])

    async def check_disconnect(self, phase):
        from unittest.mock import patch
        reached = threading.Event()
        proceed = threading.Event()
        batches = []
        execute = self.runner.execute

        def gated(batch):
            result = execute(batch)
            batches.append([(x.request_id, x.phase) for x in batch])
            if any(x.request_id == 0 and x.phase == phase for x in batch) and not reached.is_set():
                reached.set()
                if not proceed.wait(10):
                    raise RuntimeError("timeout waiting for client close")
            return result

        with patch.object(self.runner, "execute", side_effect=gated):
            response = await self.client.post("/generate", json={"prompt": "abcd", "max_new_tokens": 8, "stream": True})
            try:
                self.assertTrue(await asyncio.to_thread(reached.wait, 10))
                peer = await self.client.post("/generate", json={"prompt": "y", "max_new_tokens": 2, "stream": True})
                response.close()
                # Wait until aiohttp has delivered the disconnect to the handler.
                for _ in range(100):
                    if len(self.client.server.runner.server.connections) == 1:
                        break
                    await asyncio.sleep(0.01)
            finally:
                proceed.set()
            text = await asyncio.wait_for(peer.text(), 10)
            self.assertIn("data: [DONE]", text)
            self.assertFalse(self.engine.has_requests)
            self.assertFalse(self.runner._requests)
            self.assertEqual(self.runner.paged_kv.pool.num_free_blocks, 16)
            self.assertFalse(self.runner.gdn_pool._active)
            stop = next(i for i, batch in enumerate(batches) if (0, phase) in batch)
            self.assertTrue(all(key != 0 for batch in batches[stop + 1:] for key, _ in batch))
            fresh = await self.client.post("/generate", json={"prompt": "abcd", "max_new_tokens": 2})
            self.assertEqual(len((await fresh.json())["token_ids"]), 2)

    async def test_disconnect_during_prefill(self):
        from myvllm import Phase
        await self.check_disconnect(Phase.PREFILL)

    async def test_disconnect_during_decode(self):
        from myvllm import Phase
        await self.check_disconnect(Phase.DECODE)
