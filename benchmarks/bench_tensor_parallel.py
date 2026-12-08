"""Compare ordinary TP=1 and TP=2 generation on one host under torchrun."""
import argparse
import gc
import hashlib
import json
import os
from datetime import timedelta
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from myvllm import Engine
from myvllm.models.loader import load_text_model
from myvllm.runner import TorchRunner


def replay(runner, prompts, steps, device):
    engine = Engine(runner, token_budget=sum(map(len, prompts)))
    for prompt in prompts:
        engine.add_request(prompt, max_new_tokens=steps + 1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    first = engine.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    split = perf_counter()
    rounds = [first]
    for _ in range(steps):
        rounds.append(engine.step())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    end = perf_counter()
    if engine.has_requests:
        raise AssertionError("unfinished requests after fixed replay")
    trace = []
    for index, events in enumerate(rounds):
        if (sorted(e.request_id for e in events) != list(range(len(prompts)))
                or any(e.finished != (index == steps) for e in events)):
            raise AssertionError(f"incomplete batch at step {index}")
        trace.append([[e.request_id, e.token_id, e.finished] for e in events])
    return trace, [(split - start) * 1000, (end - split) * 1000]


def gather(value, distributed):
    if not distributed:
        return [value]
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def run_mode(args, device, prompts, vocab_size, distributed, reference=None):
    group = dist.group.WORLD if distributed else None
    model = load_text_model(args.model, device=device, gdn_backend=args.gdn_backend, tp_group=group)
    block_size = args.block_size or (256 if device.type == "cuda" else 16)
    blocks = sum((len(p) + args.decode_steps + block_size - 1) // block_size for p in prompts)
    runner = TorchRunner(model, tokenizer_vocab_size=vocab_size, block_size=block_size, kv_blocks=blocks)
    trials = []
    peak_bytes = 0
    for trial in range(args.repeats + 1):
        if distributed:
            dist.barrier()
        if device.type == "cuda" and trial:
            torch.cuda.reset_peak_memory_stats(device)
        trace, times = replay(runner, prompts, args.decode_steps, device)
        if device.type == "cuda" and trial:
            peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated(device))
        peers = gather((trace, times), distributed)
        if reference is None:
            reference = trace
        for rank, (events, _) in enumerate(peers):
            if events != reference:
                for step, (actual, expected) in enumerate(zip(events, reference)):
                    if actual != expected:
                        raise AssertionError(f"TP={len(peers)} rank={rank} trial={trial} step={step}: "
                                             f"{actual} != TP=1 {expected}")
                raise AssertionError("generation trace length differs")
        if trial:
            trials.append([elapsed for _, elapsed in peers])

    # The end-to-end critical path is bounded by the slowest participating rank.
    first_ms = median(max(rank[0] for rank in trial) for trial in trials)
    decode_ms = median(max(rank[1] for rank in trial) for trial in trials)
    result = {
        "prefill_ms": first_ms, "decode_ms_per_step": decode_ms / args.decode_steps,
        "prefill_tokens_per_s": 1000 * sum(map(len, prompts)) / first_ms,
        "decode_tokens_per_s": 1000 * len(prompts) * args.decode_steps / decode_ms,
        "raw_phase_ms_by_trial_and_rank": trials,
        "peak_allocated_bytes_by_rank": gather(peak_bytes, distributed)
        if device.type == "cuda" else None,
        "dtype": str(model.embed_tokens.weight.dtype), "kv_blocks": blocks, "block_size": block_size,
    }
    return reference, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--prompt", action="append", help="repeat to enqueue multiple distinct requests")
    parser.add_argument("--decode-steps", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--timeout-minutes", type=int, default=60, help="must cover the full TP=1 baseline")
    parser.add_argument("--gdn-backend", choices=("torch", "fla"), default="torch")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", 1)) != 2 or int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != 2:
        parser.error("launch with torchrun --standalone --nproc-per-node=2")
    if min(args.decode_steps, args.repeats, args.timeout_minutes) < 1 or (args.block_size is not None and args.block_size < 1):
        parser.error("sizes and repeat count must be positive")
    if args.device == "cpu" and args.gdn_backend == "fla":
        parser.error("FLA requires CUDA")
    device = torch.device(args.device)
    if device.type == "cuda":
        if torch.cuda.device_count() < 2 or not dist.is_nccl_available():
            parser.error("two visible CUDA devices and NCCL are required")
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompts = [tokenizer.encode(p) for p in args.prompt or ["The capital of France is", "Water freezes at"]]
    if any(not p for p in prompts):
        parser.error("every prompt must encode to at least one token")
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(minutes=args.timeout_minutes))
    try:
        leader = dist.get_rank() == 0
        # Finish and release TP=1 before placing TP=2 weights on the same device.
        dense = reference = failure = None
        if leader:
            try:
                reference, dense = run_mode(args, device, prompts, len(tokenizer), False)
            except (AssertionError, ImportError, OSError, RuntimeError, ValueError, MemoryError) as exc:
                failure = f"{type(exc).__name__}: {exc}"
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        message = [failure, reference]
        dist.broadcast_object_list(message, src=0)
        failure, reference = message
        if failure:
            raise RuntimeError(f"TP=1 baseline failed: {failure}")
        _, parallel = run_mode(args, device, prompts, len(tokenizer), True, reference=reference)
        devices = gather(torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(), True)
        if leader:
            print(json.dumps({
                "model": str(args.model.resolve()), "config_sha256": hashlib.sha256(
                    (args.model / "config.json").read_bytes()).hexdigest(),
                "torch": str(torch.__version__), "cuda": torch.version.cuda,
                "nccl": torch.cuda.nccl.version() if device.type == "cuda" else None,
                "devices": devices, "backend": dist.get_backend(), "gdn_backend": args.gdn_backend,
                "threads_per_rank": torch.get_num_threads(), "prompt_ids": prompts, "warmups": 1,
                "repeats": args.repeats, "decode_steps": args.decode_steps,
                "events_by_step": reference, "tp1": dense, "tp2": parallel,
            }), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
