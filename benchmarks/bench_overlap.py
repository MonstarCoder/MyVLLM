"""Replay arrivals and cancellation; measure CUDA kernels overlapping next-batch planning."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import AutoTokenizer

from myvllm import Engine
from myvllm.models.loader import load_text_model
from myvllm.runner import TorchRunner


class TracedEngine(Engine):
    def _plan_ahead(self, batch):
        with record_function("MyVLLM.plan_next_batch"):
            return super()._plan_ahead(batch)


def replay(runner, prompts, enabled, trace=False):
    engine_type = TracedEngine if trace else Engine
    engine = engine_type(runner, token_budget=16, prefill_chunk_size=4, overlap_scheduling=enabled)
    engine.add_request(prompts[0], max_new_tokens=12)
    cancel = engine.add_request(prompts[1], max_new_tokens=9)
    events = []
    while engine.has_requests:
        if len(events) == 1:
            engine.add_request(prompts[2], max_new_tokens=8)
        if len(events) == 3 and not engine.cancel_request(cancel):
            raise RuntimeError("expected a live request to cancel in the replay")
        events.append(engine.step())
    return events


def overlap_us(trace):
    """Intersect planning ranges with the union of GPU kernel intervals in this isolated replay."""
    events = json.loads(trace.read_text())["traceEvents"]
    cpu = sorted((e["ts"], e["ts"] + e["dur"]) for e in events
                 if e.get("name") == "MyVLLM.plan_next_batch" and e.get("ph") == "X")
    kernels = sorted((e["ts"], e["ts"] + e["dur"]) for e in events
                     if e.get("cat") == "kernel" and e.get("ph") == "X")
    if not cpu or not kernels:
        raise ValueError("trace must contain CPU lookahead ranges and CUDA kernels")
    merged = []
    for start, end in kernels:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    i = 0
    overlap = 0.0
    for begin, end in cpu:
        while i < len(merged) and merged[i][1] <= begin:
            i += 1
        j = i
        while j < len(merged) and merged[j][0] < end:
            overlap += min(end, merged[j][1]) - max(begin, merged[j][0])
            j += 1
    return sum(end - start for start, end in cpu), overlap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--trace", type=Path, required=True, help="output Chrome trace JSON")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or not torch.cuda.is_available():
        parser.error("CUDA and at least one measured replay are required")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompts = [tokenizer.encode(text) for text in ("The capital of France is", "A B C D E F", "red blue red blue")]
    model = load_text_model(args.model, device="cuda")
    runner = TorchRunner(model, tokenizer_vocab_size=len(tokenizer), kv_blocks=6)
    reference = replay(runner, prompts, False)
    samples = {False: [], True: []}
    for trial in range(args.repeats + 1):
        for mode in ((True, False) if trial % 2 else (False, True)):
            torch.cuda.synchronize()
            start = perf_counter()
            events = replay(runner, prompts, mode)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if events != reference:
                raise AssertionError("per-step request/token events differ")
            if trial:
                samples[mode].append(elapsed)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        traced = replay(runner, prompts, True, trace=True)
        torch.cuda.synchronize()
    if traced != reference:
        raise AssertionError("profiled events differ")
    prof.export_chrome_trace(str(args.trace))
    plan, overlap = overlap_us(args.trace)
    print(f"device={torch.cuda.get_device_name()} torch={torch.__version__} cuda={torch.version.cuda} "
          f"dtype={model.embed_tokens.weight.dtype} budget=16 prefill_chunk=4")
    for mode, times in samples.items():
        print(f"overlap={mode} replay_s={times} median_s={median(times):.4f}")
    print(f"cpu_planning_us={plan:.2f} overlapped_gpu_kernel_us={overlap:.2f} trace={args.trace}")


if __name__ == "__main__":
    main()
