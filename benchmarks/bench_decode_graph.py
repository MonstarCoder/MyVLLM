"""Measure ordinary decode with eager and piecewise CUDA Graph on the same replay."""
import argparse
import gc
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from transformers import AutoTokenizer

from myvllm import Engine
from myvllm.models.loader import load_text_model
from myvllm.runner import TorchRunner


def run(runner, batch, prompt, steps):
    engine = Engine(runner, token_budget=batch * len(prompt))
    outputs = [[] for _ in range(batch)]
    for _ in outputs:
        engine.add_request(prompt, max_new_tokens=steps + 1)
    first = engine.step()
    assert len(first) == batch
    for event in first:
        outputs[event.request_id].append(event.token_id)
    torch.cuda.synchronize()
    start = perf_counter()
    while engine.has_requests:
        for event in engine.step():
            outputs[event.request_id].append(event.token_id)
    torch.cuda.synchronize()
    return outputs, (perf_counter() - start) * 1000 / steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--buckets", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--gdn-backend", choices=("torch", "fla"), default="torch")
    args = parser.parse_args()
    if min(args.batch, args.steps, args.repeats, *args.buckets) < 1 or max(args.buckets) < args.batch:
        parser.error("positive sizes and a bucket covering the batch are required")
    if not torch.cuda.is_available():
        parser.error("CUDA required for capture and timing")
    model = load_text_model(args.model, device="cuda", gdn_backend=args.gdn_backend)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt = tokenizer.encode("red blue red blue red blue")
    blocks = args.batch * ((len(prompt) + args.steps + 255) // 256)
    print(f"gpu={torch.cuda.get_device_name()} torch={torch.__version__} cuda={torch.version.cuda} "
          f"batch={args.batch} buckets={args.buckets} steps={args.steps} gdn={args.gdn_backend} "
          f"dtype={model.embed_tokens.weight.dtype} repeats={args.repeats}")
    reference = None
    for name, buckets in (("eager", ()), ("graph", tuple(args.buckets))):
        runner = TorchRunner(model, tokenizer_vocab_size=len(tokenizer), kv_blocks=blocks, decode_graph_buckets=buckets)
        samples = []
        for trial in range(args.repeats + 1):
            outputs, ms = run(runner, args.batch, prompt, args.steps)
            if reference is None:
                reference = outputs
            if outputs != reference:
                raise AssertionError(f"{name} trial {trial} diverged from eager greedy tokens")
            if buckets and runner.decode_graphs.replays != (trial + 1) * args.steps:
                raise AssertionError("graph-enabled replay fell back to eager")
            if trial:
                samples.append(ms)
        print(f"{name} decode_ms_per_step={samples} median_ms={median(samples):.3f}", flush=True)
        del runner
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
