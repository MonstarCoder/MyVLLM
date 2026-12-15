"""Offline text completion with paged KV caching."""
import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist

from myvllm.cache.paged_kv import cuda_paged_kernel
from .checkpoint import TextCheckpoint, checkpoint_eos_ids
from .runner import TorchRunner
from .models.loader import load_text_model
from myvllm.engine import Engine
from myvllm.engine.ngram import lookup_bounds
from myvllm.sampling.params import SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local Qwen3.8-27B or Qwen4-35B-A3B checkpoint directory")
    parser.add_argument("prompt", help="raw text completion prompt")
    parser.add_argument("--max-new-tokens", type=int, default=2)
    parser.add_argument("--token-budget", type=int, default=64)
    parser.add_argument("--draft-method", choices=("ngram", "mtp", "dflash2"), default="ngram")
    parser.add_argument("--draft-model", type=Path, help="local DFlash2 checkpoint directory")
    parser.add_argument("--draft-tokens", type=int, default=0, help="maximum draft length for greedy decode")
    parser.add_argument("--prompt-lookup-min", type=int, help="shortest token suffix to match (default range: 2–5)")
    parser.add_argument("--prompt-lookup-max", type=int, help="longest token suffix to match (one bound fixes n)")
    parser.add_argument("--prefill-chunk-size", type=int, help="maximum prefill tokens per request per step")
    parser.add_argument("--overlap-scheduling", action="store_true", help="plan the next ordinary CUDA batch during forward")
    parser.add_argument("--qwen4-tokenwise", action="store_true",
                        help="run Qwen4 CPU one row at a time for chunk consistency checks (slow)")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="default: CUDA when available for Qwen3.8, else CPU")
    parser.add_argument("--decode-graph-buckets", nargs="+", type=int, default=(), metavar="SIZE",
                        help="enable piecewise CUDA graphs for ordinary decode, e.g. 1 2 4 8")
    parser.add_argument("--tp-size", type=int, default=1, help="number of tensor parallel ranks, launched with torchrun")
    parser.add_argument("--gdn-backend", choices=("torch", "fla"), default="torch")
    parser.add_argument("--kv-cache", choices=("paged", "contiguous"), default="paged")
    parser.add_argument("--kv-blocks", type=int, help="override automatic physical block count")
    parser.add_argument("--block-size", type=int, help="slots per block (CPU: 16, CUDA: 256)")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 uses greedy decoding")
    parser.add_argument("--top-k", type=int, default=0, help="maximum candidates (0 or -1 disables)")
    parser.add_argument("--top-p", type=float, default=1.0, help="nucleus probability threshold")
    parser.add_argument("--seed", type=int, help="request-local sampling seed")
    args = parser.parse_args()
    if args.tp_size < 1 or int(os.environ.get("WORLD_SIZE", 1)) != args.tp_size:
        parser.error("--tp-size must match the torchrun world size")
    if args.tp_size > 1 and (args.draft_tokens or args.decode_graph_buckets or args.overlap_scheduling):
        parser.error("TP supports eager generation without drafting or overlap scheduling")
    if args.max_new_tokens < 1 or args.token_budget < 1:
        parser.error("--max-new-tokens and --token-budget must be positive")
    if any(size < 1 for size in args.decode_graph_buckets):
        parser.error("--decode-graph-buckets sizes must be positive")
    if args.draft_tokens < 0:
        parser.error("--draft-tokens must be non-negative")
    if args.draft_method == "dflash2" and args.draft_tokens and args.draft_model is None:
        parser.error("DFlash2 requires --draft-model")
    if args.draft_model is not None and args.draft_method != "dflash2":
        parser.error("--draft-model requires --draft-method dflash2")
    if args.prefill_chunk_size is not None and args.prefill_chunk_size < 1:
        parser.error("--prefill-chunk-size must be positive")
    if (args.block_size is not None and args.block_size < 1) or (args.kv_blocks is not None and args.kv_blocks < 1):
        parser.error("--kv-blocks and --block-size must be positive")
    if args.kv_cache == "contiguous" and (args.kv_blocks is not None or args.block_size is not None):
        parser.error("--kv-blocks and --block-size require --kv-cache paged")
    checkpoint = TextCheckpoint(args.model, tokenwise=args.qwen4_tokenwise)
    device = checkpoint.device(args.device, parser)
    if checkpoint.qwen4 and (args.kv_cache != "paged" or args.tp_size != 1 or (args.draft_tokens and args.draft_method == "dflash2")
                             or args.decode_graph_buckets or args.overlap_scheduling):
        parser.error("Qwen4 requires single-rank CPU, paged KV and ngram or mtp drafts")
    if args.gdn_backend == "fla" and device != "cuda":
        parser.error("--gdn-backend fla requires CUDA")
    if args.tp_size > 1 and device == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if device == "cuda" and args.kv_cache == "paged":
        try:
            cuda_paged_kernel(args.block_size or 256)
        except (ImportError, ValueError) as exc:
            parser.error(str(exc))
    try:
        lookup_bounds(args.prompt_lookup_min, args.prompt_lookup_max)
        sampling_params = SamplingParams(temperature=args.temperature, top_k=args.top_k,
                                         top_p=args.top_p, seed=args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    if args.tp_size == 1:
        generate(args, checkpoint, device, sampling_params, parser)
        return
    dist.init_process_group("nccl" if device == "cuda" else "gloo")
    try:
        generate(args, checkpoint, device, sampling_params, parser, tp_group=dist.group.WORLD)
    finally:
        dist.destroy_process_group()


def generate(args, checkpoint, device, sampling_params, parser, tp_group=None):
    tokenizer = checkpoint.tokenizer()
    tokens = tokenizer.encode(args.prompt)
    if not tokens:
        parser.error("prompt must encode to at least one token")
    eos_ids = checkpoint_eos_ids(args.model, tokenizer)
    max_positions = len(tokens) + args.max_new_tokens - 1
    if checkpoint.qwen4:
        if max_positions > checkpoint.config["max_position_embeddings"]:
            parser.error("prompt and output budget exceed the Qwen4 context limit")
        runner = checkpoint.qwen4_runner(tokenizer, max_positions, block_size=args.block_size or 16,
                                         kv_blocks=args.kv_blocks, load_mtp=args.draft_method == "mtp" and args.draft_tokens > 0)
    else:
        model = load_text_model(args.model, device=device, gdn_backend=args.gdn_backend, tp_group=tp_group,
                                load_mtp=args.draft_method == "mtp" and args.draft_tokens > 0)
        drafter = None
        if args.draft_method == "dflash2" and args.draft_tokens:
            from .models.dflash2 import load_dflash2
            drafter = load_dflash2(args.draft_model, model)
        runner = TorchRunner(model, tokenizer_vocab_size=len(tokenizer), dflash2=drafter,
                             decode_graph_buckets=tuple(args.decode_graph_buckets),
                             kv_cache=args.kv_cache, kv_blocks=args.kv_blocks, block_size=args.block_size,
                             max_cache_tokens=max_positions if args.kv_cache == "paged" else None)
    engine = Engine(runner, token_budget=args.token_budget, eos_ids=eos_ids, overlap_scheduling=args.overlap_scheduling,
                    prefill_chunk_size=args.prefill_chunk_size, draft_tokens=args.draft_tokens, draft_method=args.draft_method,
                    prompt_lookup_min=args.prompt_lookup_min, prompt_lookup_max=args.prompt_lookup_max)
    engine.add_request(tokens, max_new_tokens=args.max_new_tokens, sampling_params=sampling_params)
    output = []
    while engine.has_requests:
        output.extend(event.token_id for event in engine.step())
    if tp_group is None or dist.get_rank(tp_group) == 0:
        print(tokenizer.decode(output, skip_special_tokens=True))


if __name__ == "__main__":
    main()
