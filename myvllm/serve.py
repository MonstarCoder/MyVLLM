"""Serve single-device Qwen text generation over HTTP and Server-Sent Events."""
import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

from aiohttp import web
from jinja2.exceptions import TemplateError
from tokenizers.decoders import DecodeStream

from myvllm.sampling.params import SamplingParams
from myvllm.serving.driver import EngineDriver


def parse_request(body, chat, tokenizer, model_name, context_limit):
    if not isinstance(body, dict):
        raise ValueError("expected a JSON object")
    limit_key = "max_tokens" if chat else "max_new_tokens"
    input_key = "messages" if chat else "prompt"
    allowed = {input_key, limit_key, "stream", "model", "temperature", "top_k", "top_p", "seed"}
    if chat:
        allowed.add("stream_options")
    if unknown := body.keys() - allowed:
        raise ValueError(f"unsupported fields: {', '.join(sorted(unknown))}")
    if body.get("model", model_name) != model_name:
        raise ValueError("unknown model")
    stream = body.get("stream", False)
    limit = body.get(limit_key, 128)
    if type(stream) is not bool or type(limit) is not int or limit < 1:
        raise ValueError(f"expected a boolean stream and positive integer {limit_key}")
    options = body.get("stream_options", {})
    if "stream_options" in body and (not stream or not isinstance(options, dict)
            or options.keys() - {"include_usage"} or type(options.get("include_usage", False)) is not bool):
        raise ValueError("stream_options requires a stream and accepts a boolean include_usage")
    for name in ("temperature", "top_p"):
        if name in body and type(body[name]) not in (float, int):
            raise ValueError(f"{name} must be a number")
    params = SamplingParams(**{k: body[k] for k in ("temperature", "top_p", "top_k", "seed") if k in body})
    if chat:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("expected a nonempty messages array")
        for msg in messages:
            if (not isinstance(msg, dict) or msg.keys() != {"role", "content"}
                    or msg.get("role") not in ("system", "user", "assistant") or not isinstance(msg["content"], str)):
                raise ValueError("each message needs a text content and a supported role")
        try:
            tokens = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                                   add_generation_prompt=True, enable_thinking=False)
        except TypeError as exc:
            raise ValueError("messages must contain valid Unicode text") from exc
    else:
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("expected a nonempty text prompt")
        try:
            tokens = tokenizer.encode(prompt)
        except TypeError as exc:
            raise ValueError("prompt must contain valid Unicode text") from exc
    if not tokens or len(tokens) + limit - 1 > context_limit:
        raise ValueError(f"prompt and output budget must fit {context_limit} computed positions")
    return tokens, limit, params, stream, options.get("include_usage", False)


def create_app(engine, tokenizer, model_name, context_limit, eos_ids):
    driver = EngineDriver(engine)
    app = web.Application()
    eos_ids = frozenset(eos_ids)

    async def lifecycle(app):
        task = asyncio.create_task(driver.run())
        yield
        driver.stop()
        await task

    async def models(request):
        return web.json_response({"object": "list", "data": [
            {"id": model_name, "object": "model", "owned_by": "myvllm", "created": 0}]})

    async def generate(request):
        chat = request.path == "/v1/chat/completions"
        try:
            try:
                body = await request.json()
            except LookupError as exc:
                raise ValueError("unknown request character encoding") from exc
            tokens, limit, params, stream, include_usage = parse_request(body, chat, tokenizer, model_name, context_limit)
        except (ValueError, TemplateError, OverflowError) as exc:
            return web.json_response({"error": {"message": str(exc), "type": "invalid_request_error"}}, status=400)

        ticket = driver.submit(tokens, limit, params)
        meta = {"id": "chatcmpl-" + uuid.uuid4().hex, "model": model_name, "created": int(time.time())} if chat else {}
        ids = []
        response = None

        async def send(data):
            await response.write(("data: " + json.dumps(data, ensure_ascii=False) + "\n\n").encode())

        def chunk(delta, reason=None):
            return {**meta, "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}

        try:
            if stream:
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
                await response.prepare(request)
                decoder = DecodeStream(skip_special_tokens=True)
                emitted = 0
                if chat:
                    await send(chunk({"role": "assistant"}))
            while True:
                event = await ticket.events.get()
                if isinstance(event, Exception):
                    if not stream:
                        return web.json_response({"error": {"message": str(event)}}, status=500)
                    await send({"error": {"message": str(event)}})
                    await response.write(b"data: [DONE]\n\n")
                    return response
                ids.append(event.token_id)
                if stream:
                    part = decoder.step(tokenizer.backend_tokenizer, event.token_id)
                    if part:
                        emitted += len(part)
                        await send(chunk({"content": part}) if chat else {"text": part})
                if event.finished:
                    break
            text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            reason = "stop" if ids[-1] in eos_ids else "length"
            usage = {"prompt_tokens": len(tokens), "completion_tokens": len(ids), "total_tokens": len(tokens) + len(ids)}
            if stream:
                # A length cutoff may leave trailing UTF-8 bytes buffered in DecodeStream.
                tail = text[emitted:]
                if tail:
                    await send(chunk({"content": tail}) if chat else {"text": tail})
                await send(chunk({}, reason) if chat else {"text": "", "finish_reason": reason})
                if include_usage:
                    await send({**meta, "object": "chat.completion.chunk", "choices": [], "usage": usage})
                await response.write(b"data: [DONE]\n\n")
                return response
            if chat:
                return web.json_response({**meta, "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason}],
                    "usage": usage})
            return web.json_response({"text": text, "token_ids": ids, "finish_reason": reason})
        finally:
            driver.discard(ticket)

    app.cleanup_ctx.append(lifecycle)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/generate", generate)
    app.router.add_post("/v1/chat/completions", generate)
    return app


def main():
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from myvllm.engine import Engine
    from myvllm.generate import checkpoint_eos_ids
    from myvllm.models.loader import load_text_model
    from myvllm.runner import TorchRunner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--model-name", default="Qwen3.8-27B")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--context-limit", type=int, default=4096)
    parser.add_argument("--token-budget", type=int, default=256)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if min(args.context_limit, args.token_budget) < 1 or not 1 <= args.port <= 65535:
        parser.error("invalid context limit, token budget, or port")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.get_chat_template()
    cfg = AutoConfig.from_pretrained(args.model, local_files_only=True).get_text_config()
    limit = min(args.context_limit, cfg.max_position_embeddings)
    model = load_text_model(args.model, device=device)
    runner = TorchRunner(model, tokenizer_vocab_size=len(tokenizer), max_cache_tokens=limit)
    limit = min(limit, runner.kv_capacity.num_blocks * runner.kv_capacity.block_size)
    eos_ids = checkpoint_eos_ids(args.model, tokenizer)
    engine = Engine(runner, token_budget=args.token_budget, eos_ids=eos_ids)
    web.run_app(create_app(engine, tokenizer, args.model_name, limit, eos_ids),
                host=args.host, port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
