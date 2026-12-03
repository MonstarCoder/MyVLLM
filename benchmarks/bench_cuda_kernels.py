"""Validate and time one Qwen3.8-27B attention/GDN operator on CUDA, without model weights."""
import argparse
from importlib.metadata import version
from statistics import median

import torch
from torch.nn import functional as F

from myvllm.cache.gdn_pool import DeltaState
from myvllm.cache.paged_kv import CUDAPageView, cuda_paged_kernel
from myvllm.models.gdn_kernel import FLAKernels
from myvllm.models.qwen_text import advance_memory


def event_ms(call, warmup, repeats):
    for _ in range(warmup):
        call()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(repeats)]
    for start, end in pairs:
        start.record()
        call()
        end.record()
    pairs[-1][1].synchronize()
    return median(start.elapsed_time(end) for start, end in pairs)


def compare(name, actual, expected, atol, rtol):
    maximum = (actual.float() - expected.float()).abs().max().item()
    print(f"{name} max_abs={maximum:.6g}")
    torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=rtol)


def gdn_case(length, warm, kernels):
    # Match the layer's channels-first convolution output, including its strides.
    channels = (16 * 128, 16 * 128, 48 * 128)
    mixed = torch.randn(sum(channels), length, device="cuda", dtype=torch.bfloat16).T
    q, k, v = (part.reshape(length, -1, 128) for part in mixed.split(channels, dim=1))
    log_decay = -torch.rand(length, 48, device="cuda")
    beta = torch.rand_like(log_decay)
    shape = (48, 128, 128)
    source = DeltaState(None, torch.randn(shape, device="cuda") * 0.1) if warm else None
    def run_fla():
        return kernels.run(q, k, v, log_decay, beta, source)

    def run_torch():
        query, key = (x.float() for x in (q, k))
        query, key = ((x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).repeat_interleave(3, dim=1)
                      for x in (query, key))
        query = query * 128 ** -0.5
        value, decay = v.float(), log_decay.exp()
        memory = torch.zeros(shape, device="cuda") if source is None else source.memory
        dest = torch.empty_like(memory) if source is not None else memory
        rows = []
        for i in range(length):
            memory = advance_memory(memory, key[i], value[i], decay[i], beta[i], dest)
            rows.append((memory * query[i, :, :, None]).sum(1))
        return torch.stack(rows).to(v.dtype), memory

    rows, state = run_fla()
    reference_rows, reference_state = run_torch()
    assert state.dtype == torch.float32
    compare("gdn.out", rows, reference_rows, 0.005, 0.025)
    compare("gdn.memory", state, reference_state, 0.015, 0.03)
    return run_fla, run_torch


def attention_case(length, prefix, kernel):
    size, heads, kv_heads, dim = 256, 24, 4, 256
    total = prefix + length
    blocks = (total + size - 1) // size
    # Reverse physical page order. A cross-page append cannot use a contiguous slice.
    table = torch.arange(blocks - 1, -1, -1, device="cuda", dtype=torch.int32)[None]
    keys, values = (torch.randn(blocks, size, kv_heads, dim, device="cuda", dtype=torch.bfloat16)
                    for _ in range(2))
    q = torch.randn(length, heads, dim, device="cuda", dtype=keys.dtype)
    k, v = (torch.randn(length, kv_heads, dim, device="cuda", dtype=keys.dtype) for _ in range(2))
    logical_k, logical_v = (buf[table[0].long()].flatten(0, 1)[:total] for buf in (keys, values))
    page = CUDAPageView(keys, values, table, torch.tensor([prefix], device="cuda", dtype=torch.int32), kernel)
    mask = (torch.arange(total, device="cuda") <= prefix + torch.arange(length, device="cuda")[:, None]
            if prefix and length > 1 else None)

    def run_dense():
        logical_k[prefix:].copy_(k)
        logical_v[prefix:].copy_(v)
        out = F.scaled_dot_product_attention(q.transpose(0, 1)[None], logical_k.transpose(0, 1)[None],
                                             logical_v.transpose(0, 1)[None], attn_mask=mask,
                                             is_causal=not prefix and length > 1, enable_gqa=True)
        return out[0].transpose(0, 1)

    def run_paged():
        return page.attend(q, k, v)

    compare("attention.out", run_paged(), run_dense(), 0.02, 0.02)
    for name, buf, dense in (("key", keys, logical_k), ("value", values, logical_v)):
        torch.testing.assert_close(buf[table[0].long()].flatten(0, 1)[:total], dense, atol=0, rtol=0)
    return run_paged, run_dense


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill", type=int, default=257)
    parser.add_argument("--prefix", type=int, default=1024, help="cached attention tokens before decode")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if min(args.prefill, args.prefix, args.warmup, args.repeats) < 1:
        parser.error("lengths and repeat counts must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA required for kernel execution and event timing")
    kernels, flash = FLAKernels.load(), cuda_paged_kernel(256)
    torch.manual_seed(42)
    print(f"device={torch.cuda.get_device_name()} torch={torch.__version__} cuda={torch.version.cuda} "
          f"fla-core={version('fla-core')} flash-attn={version('flash-attn')} BF16 "
          f"prefill={args.prefill} decode_prefix={args.prefix} warmup={args.warmup} repeats={args.repeats}")
    for phase, length, prefix in (("prefill", args.prefill, 0), ("decode", 1, args.prefix)):
        for operator, functions in (("attention", attention_case(length, prefix, flash)),
                                    ("gdn", gdn_case(length, bool(prefix), kernels))):
            optimized, reference = functions
            print(f"{phase} {operator} optimized_ms={event_ms(optimized, args.warmup, args.repeats):.4f} "
                  f"torch_ms={event_ms(reference, args.warmup, args.repeats):.4f}")


if __name__ == "__main__":
    main()
