"""Measure inter-token latency when another request starts prefill."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

from myvllm import Engine
from myvllm.models.loader import load_text_model
from myvllm.runner import TorchRunner


def replay(model, chunk_size):
    long_prompt = [760, 6511, 314, 9338] * 8
    runner = TorchRunner(model, max_cache_tokens=512)
    pages = runner.kv_capacity
    # A consumes three prompt and four decode inputs. B consumes its prompt.
    if pages.claim(7) + pages.claim(len(long_prompt)) > pages.num_blocks:
        raise ValueError("KV pool too small for concurrent requests in this workload")
    engine = Engine(runner, token_budget=33, prefill_chunk_size=chunk_size)
    a = engine.add_request([760, 6511, 314], max_new_tokens=5)
    first, = engine.step()
    previous = perf_counter()
    outputs = {a: [first.token_id]}
    arrival = perf_counter()
    b = engine.add_request(long_prompt, max_new_tokens=1)
    outputs[b] = []
    gaps = []
    ttft = None
    step = 0
    while engine.has_requests:
        step += 1
        events = engine.step()
        now = perf_counter()
        for event in events:
            outputs[event.request_id].append(event.token_id)
            if event.request_id == a:
                gaps.append(now - previous)
                previous = now
            else:
                expected_step = 1 if chunk_size is None else (len(long_prompt) + chunk_size - 1) // chunk_size
                assert step == expected_step, "B did not finish at the expected chunk boundary"
                ttft = now - arrival
    assert len(gaps) == 4 and ttft is not None
    return outputs, gaps, ttft


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    model = load_text_model(args.model, device=args.device)
    samples = {None: [], 8: []}
    reference = None
    for run in range(4):
        for size in ((None, 8) if run % 2 == 0 else (8, None)):
            outputs, gaps, ttft = replay(model, size)
            if reference is None:
                reference = outputs
            if outputs != reference:
                raise AssertionError(f"greedy output mismatch: {outputs} vs {reference}")
            if run:
                samples[size].append([*gaps, ttft])
            print(f"run={run} cap={size} ITL={gaps} TTFT={ttft:.3f}", flush=True)
    for size, rows in samples.items():
        *gaps, ttft = [round(median(values), 3) for values in zip(*rows)]
        print(f"cap={size} median_ITL_s={gaps} median_TTFT_s={ttft} outputs={reference}")
