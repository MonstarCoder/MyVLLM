"""Compare single-layer QSA on fragmented CPU KV pages with Transformers eager."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from myvllm.cache.paged_kv import CPUPageView
from myvllm.models.qwen4_qsa import load_qwen4_attention


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--layer", type=int, default=3)
    args = parser.parse_args()
    cfg = Qwen4MoeTextConfig.from_pretrained(args.model, local_files_only=True)
    cfg._attn_implementation = "eager"
    layer = load_qwen4_attention(args.model, args.layer)
    with torch.device("meta"):
        ref = hf.Qwen4MoeTextAttention(cfg, args.layer)
    ref.load_state_dict(layer.state_dict(), assign=True)
    chunks = [3, cfg.indexer_budget - 3, cfg.indexer_compress_ratio, 1, 8, 1]
    length = sum(chunks)
    x = torch.randn(length, cfg.hidden_size, generator=torch.Generator().manual_seed(42)).bfloat16()
    cos, sin = hf.Qwen4MoeTextRotaryEmbedding(cfg)(x, torch.arange(length)[None, :])
    page_size = 256
    count = (length + page_size - 1) // page_size
    runs = tuple(((count - i - 1) * page_size, min(page_size, length - i * page_size)) for i in range(count))
    whole = None
    for plan in ([length], chunks):
        keys = x.new_full((count * page_size, cfg.num_key_value_heads, cfg.head_dim), torch.nan)
        pages = CPUPageView(keys, torch.full_like(keys, torch.nan), (), runs)
        state = layer.indexer.new_state(length)
        cache = DynamicCache(config=cfg)
        start = 0
        for n in plan:
            end = start + n
            actual = layer(x[start:end], state, pages.span(start, n), cos[0], sin[0])
            with patch.object(hf, "select_topk_indices", partial(hf.select_topk_indices, deterministic=True)):
                expected, _ = ref(x[None, start:end], (cos[:, start:end], sin[:, start:end]),
                                  torch.arange(end + 1)[None, :], cache=cache)
            target = expected[0].float()
            error = actual.float() - target
            relative = error.norm() / target.norm()
            row_error = (error.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-12)).max()
            print(f"range=[{start},{end}) max_abs={error.abs().max().item():.6g} "
                  f"rel_l2={relative.item():.6g} max_row_rel_l2={row_error.item():.6g}", flush=True)
            if not torch.isfinite(row_error) or row_error > 0.02:
                raise AssertionError("per-query relative output error exceeds 2%")
            if whole is None:
                whole = actual.float()
            else:
                baseline = whole[start:end]
                cross = ((actual.float() - baseline).norm(dim=-1) / baseline.norm(dim=-1).clamp_min(1e-12)).max()
                if not torch.isfinite(cross) or cross > 0.02:
                    raise AssertionError("chunked and whole outputs differ by more than 2% per query")
            start = end


if __name__ == "__main__":
    main()
