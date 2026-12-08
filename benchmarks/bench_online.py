"""Replay fixed arrivals against a streaming chat completions endpoint."""
import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import aiohttp


async def sse_data(content):
    """aiohttp iterates complete lines regardless of TCP packet boundaries."""
    fields = []
    async for raw in content:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line and fields:
            yield "\n".join(fields)
            fields.clear()
        elif line.startswith("data:"):
            fields.append(line[5:].removeprefix(" "))


async def measure(session, endpoint, model, entry, origin):
    due = entry["arrival_ms"] / 1000
    await asyncio.sleep(max(0, origin + due - perf_counter()))
    body = {"model": model, "messages": [{"role": "user", "content": entry["prompt"]}],
            "temperature": 0, "max_tokens": entry["max_tokens"], "stream": True,
            "stream_options": {"include_usage": True}}
    start = perf_counter()
    times, texts = [], []
    row = {"id": entry["id"], "scheduled_ms": entry["arrival_ms"], "sent_ms": (start-origin)*1000,
           "max_tokens": entry["max_tokens"], "ok": False, "text_chunk_ms": times}
    usage = reason = None
    try:
        async with session.post(endpoint, json=body) as response:
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}: {(await response.content.read(512)).decode(errors='replace')}")
            if response.content_type != "text/event-stream":
                raise ValueError("expected text/event-stream")
            async for payload in sse_data(response.content):
                now = perf_counter()
                if payload == "[DONE]":
                    if usage is None or reason not in ("stop", "length"):
                        raise ValueError("missing token usage or successful finish_reason")
                    if not 1 <= usage["completion_tokens"] <= entry["max_tokens"] or usage["prompt_tokens"] < 1:
                        raise ValueError("token usage outside the requested budget")
                    row.update(ok=True, finish_reason=reason, **usage)
                    break
                frame = json.loads(payload)
                if "error" in frame:
                    raise ValueError(str(frame["error"]))
                choices = frame["choices"]
                if not isinstance(choices, list):
                    raise ValueError("invalid choices")
                if not choices and reason is not None and frame.get("usage") is not None:
                    usage = {key: frame["usage"][key] for key in ("prompt_tokens", "completion_tokens")}
                    if any(type(n) is not int or n < 0 for n in usage.values()):
                        raise ValueError("invalid token usage")
                if choices and reason is not None:
                    raise ValueError("completion choice after finish")
                for choice in choices:
                    if choice["index"] != 0:
                        raise ValueError("unexpected extra completion choice")
                    delta = choice["delta"]
                    if delta.get("reasoning") or delta.get("reasoning_content"):
                        raise ValueError("unexpected reasoning stream; check the chat template")
                    part = delta.get("content")
                    if part:
                        if not isinstance(part, str):
                            raise ValueError("expected a text delta")
                        times.append((now-start)*1000)
                        texts.append(part)
                    if choice.get("finish_reason") is not None:
                        reason = choice["finish_reason"]
            else:
                raise ValueError("stream ended before [DONE]")
        end = now
    except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, TypeError, AttributeError, ValueError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        end = perf_counter()
    row.update(end_ms=(end-origin)*1000, latency_ms=(end-start)*1000,
               first_text_ms=times[0] if times else None, text="".join(texts))
    return row


def percentiles(values):
    if not values:
        return {"count": 0, "p50": None, "p95": None}
    values = sorted(values)
    return {"count": len(values), **{f"p{p}": values[math.ceil(p / 100 * len(values)) - 1] for p in (50, 95)}}


def summarize(trials):
    rows = [r for trial in trials for r in trial]
    good = [r for r in rows if r["ok"]]
    seconds = sum(max(r["end_ms"] for r in trial) for trial in trials) / 1000
    gaps = [b-a for r in good for a, b in zip(r["text_chunk_ms"], r["text_chunk_ms"][1:])]
    first_by_id = {key: percentiles([r["first_text_ms"] for r in good
                                      if r["id"] == key and r["first_text_ms"] is not None])
                   for key in dict.fromkeys(r["id"] for r in rows)}
    return {"requests": len(rows), "first_text_ms_by_id": first_by_id, "completed": len(good), "completion_rate": len(good)/len(rows),
            "first_text_ms": percentiles([r["first_text_ms"] for r in good if r["first_text_ms"] is not None]),
            "request_ms": percentiles([r["latency_ms"] for r in good]), "text_chunk_gap_ms": percentiles(gaps),
            "output_tokens_per_s": sum(r["completion_tokens"] for r in good)/seconds,
            "measurement_seconds": seconds}


async def run(args, workloads):
    endpoint = args.base_url.rstrip("/") + "/v1/chat/completions"
    report = {"endpoint": endpoint, "model": args.model, "temperature": 0, "warmups": args.warmups,
              "repeats": args.repeats, "timeout_s": args.timeout,
              "metadata": json.loads(args.metadata.read_text()) if args.metadata else {},
              "scenarios": {}}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=args.timeout),
                                     connector=aiohttp.TCPConnector(limit=0)) as session:
        for name in args.scenario or workloads:
            entries = workloads[name]
            item = {"workload": entries, "warmup_trials": [], "trials": []}
            report["scenarios"][name] = item
            for trial in range(args.warmups + args.repeats):
                origin = perf_counter()
                rows = await asyncio.gather(*(measure(session, endpoint, args.model, entry, origin) for entry in entries))
                item["warmup_trials" if trial < args.warmups else "trials"].append(rows)
            item["summary"] = summarize(item["trials"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen3.8-27B")
    parser.add_argument("--workload", type=Path, default=Path(__file__).parent / "workloads/online.json")
    parser.add_argument("--scenario", action="append", help="select a workload group (default: all)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--metadata", type=Path, help="JSON with server revision, hardware and launch configuration")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmups < 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("invalid repeat, warmup or timeout value")
    if args.scenario and len(set(args.scenario)) != len(args.scenario):
        parser.error("select each scenario only once")
    raw = args.workload.read_bytes()
    workloads = json.loads(raw)
    if not isinstance(workloads, dict) or not workloads:
        parser.error("expected one or more named workloads")
    for name in args.scenario or workloads:
        entries = workloads.get(name)
        if not isinstance(entries, list) or not entries:
            parser.error(f"unknown or empty scenario {name}")
        ids = set()
        for row in entries:
            if (not isinstance(row, dict) or not isinstance(row.get("id"), str) or row["id"] in ids
                    or not isinstance(row.get("prompt"), str) or not row["prompt"]
                    or type(row.get("arrival_ms")) is not int or row["arrival_ms"] < 0
                    or type(row.get("max_tokens")) is not int or row["max_tokens"] < 1):
                parser.error(f"invalid or duplicate workload entry in {name}")
            ids.add(row["id"])
    report = asyncio.run(run(args, workloads))
    report["workload_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v["summary"] for k, v in report["scenarios"].items()}, indent=2))
    if any(not r["ok"] for v in report["scenarios"].values()
           for trial in v["warmup_trials"] + v["trials"] for r in trial):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
