import asyncio
import importlib.util
import json
from time import perf_counter
import unittest


@unittest.skipUnless(importlib.util.find_spec("aiohttp"), "install the serve extra")
class OnlineBenchmarkTest(unittest.IsolatedAsyncioTestCase):
    async def test_text_timing_usage_and_incomplete_streams(self):
        from aiohttp import ClientSession, web
        from aiohttp.test_utils import TestServer
        from benchmarks.bench_online import measure, summarize

        async def serve(request):
            body = await request.json()
            self.assertTrue(body["stream_options"]["include_usage"])
            mode = body["messages"][0]["content"]
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            def choice(delta, reason=None):
                return {"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
            frames = [choice({"role": "assistant"})]
            if mode != "empty":
                frames.extend((choice({"content": "one two"}), choice({"content": " three"})))
            if mode == "early-usage":
                frames.append({"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1}})
            frames.append(choice({}, "stop"))
            if mode not in ("no-usage", "early-usage"):
                frames.append({"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 4}})
            await response.write(b": keepalive\r\n\r\n")
            for frame in frames:
                data = json.dumps(frame).encode()
                await response.write(b"data: " + data[:8])
                await asyncio.sleep(0)
                await response.write(data[8:] + b"\r\n\r\n")
            if mode != "truncated":
                await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        app.router.add_post("/", serve)
        async with TestServer(app) as server, ClientSession() as session:
            start = perf_counter()
            records = await asyncio.gather(*(measure(session, server.make_url("/"), "tiny",
                {"id": str(i), "arrival_ms": i, "prompt": mode, "max_tokens": 4}, start)
                for i, mode in enumerate(("valid", "empty", "no-usage", "truncated", "early-usage"))))
        valid, empty, missing, truncated, early = records
        self.assertTrue(valid["ok"])
        self.assertEqual(valid["text"], "one two three")
        self.assertEqual(len(valid["text_chunk_ms"]), 2)
        self.assertEqual(valid["completion_tokens"], 4)
        self.assertTrue(empty["ok"])
        self.assertIsNone(empty["first_text_ms"])
        self.assertFalse(missing["ok"])
        self.assertFalse(truncated["ok"])
        self.assertFalse(early["ok"])
        stats = summarize([records])
        self.assertEqual(stats["completion_rate"], 0.4)
        self.assertEqual(stats["first_text_ms"]["count"], 1)
        self.assertEqual(stats["text_chunk_gap_ms"]["count"], 1)
        self.assertAlmostEqual(stats["output_tokens_per_s"] * stats["measurement_seconds"], 8)
