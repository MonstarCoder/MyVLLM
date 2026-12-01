"""Measure one CPU attention layer's KV update and single-query decode."""
import statistics
import time

import torch
from myvllm.cache.paged_kv import CPUPageView


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    dtype = torch.bfloat16
    length, heads, kv_heads, dim = 4095, 24, 4, 256
    keys = torch.randn(length + 1, kv_heads, dim, dtype=dtype)
    values = torch.randn_like(keys)
    q = torch.randn(heads, 1, dim, dtype=dtype)
    k = torch.randn(kv_heads, 1, dim, dtype=dtype)
    v = torch.randn_like(k)
    page = CPUPageView(keys, values, ((0, length),), ((length, 1),))
    old_k = keys[:-1].transpose(0, 1).contiguous()
    old_v = values[:-1].transpose(0, 1).contiguous()

    def contiguous():
        k_all = torch.cat((old_k, k), dim=1).repeat_interleave(heads // kv_heads, dim=0)
        v_all = torch.cat((old_v, v), dim=1).repeat_interleave(heads // kv_heads, dim=0)
        scores = (q @ k_all.transpose(-1, -2)) * dim ** -0.5
        weights = scores.softmax(dim=-1, dtype=torch.float32).to(dtype)
        return (weights @ v_all).transpose(0, 1)

    query, new_k, new_v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)

    def paged():
        return page.attend(query, new_k, new_v)

    torch.testing.assert_close(contiguous(), paged(), atol=0.002, rtol=0.01)
    timings = {"contiguous": [], "paged": []}
    for iteration in range(35):
        cases = (("contiguous", contiguous), ("paged", paged))
        for name, fn in (cases if iteration % 2 else reversed(cases)):
            start = time.perf_counter()
            fn()
            if iteration >= 5:
                timings[name].append((time.perf_counter() - start) * 1000)
    for name, times in timings.items():
        print(f"{name} median {statistics.median(times):.3f} ms")


if __name__ == "__main__":
    main()
