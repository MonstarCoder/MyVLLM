"""Compare a full Qwen4 QSA decoder on fragmented pages with Transformers eager."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from myvllm.cache.paged_kv import CPUPageView
from myvllm.models.qwen4_decoder import load_qwen4_qsa_layer
from scripts.qwen4_decoder_reference import max_row_error, reference_decoder


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--layer", type=int, default=3)
    args = parser.parse_args()
    cfg = Qwen4MoeTextConfig.from_pretrained(args.model, local_files_only=True)
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    layer = load_qwen4_qsa_layer(args.model, args.layer)
    ref = reference_decoder(args.model, cfg, args.layer, tokens=None)
    chunks = [3, cfg.indexer_budget - 3, cfg.indexer_compress_ratio, 1]
    length = sum(chunks)
    x = torch.randn(length, cfg.hc_count * cfg.hidden_size, generator=torch.Generator().manual_seed(42)).bfloat16()
    cos, sin = hf.Qwen4MoeTextRotaryEmbedding(cfg)(x, torch.arange(length)[None])
    page_size = 256
    count = (length + page_size - 1) // page_size
    runs = tuple(((count - 1 - i) * page_size, min(page_size, length - i * page_size)) for i in range(count))
    stable_topk = partial(hf.select_topk_indices, deterministic=True)
    whole = None
    for plan in ([length], chunks):
        state = layer.self_attn.indexer.new_state(length)
        cache = DynamicCache(config=cfg)
        keys = x.new_full((count * page_size, cfg.num_key_value_heads, cfg.head_dim), torch.nan)
        pages = CPUPageView(keys, torch.full_like(keys, torch.nan), (), runs)
        start = 0
        for size in plan:
            end = start + size
            view = pages.span(start, size)
            actual = layer(x[start:end], state, view, cos[0], sin[0])
            with patch.object(hf, "select_topk_indices", stable_topk):
                expected = ref(x[None, start:end], (cos[:, start:end], sin[:, start:end]),
                               attention_mask=torch.arange(end + 1)[None], cache=cache)[0]
            cached = cache.layers[args.layer]
            if state.length != end or cached.keys.shape[-2] != end:
                raise AssertionError("cache length differs from the processed prefix")
            groups, tail = divmod(end, cfg.indexer_compress_ratio)
            oracle_groups = cached.compressed_states["indexer"][0, :groups].float()
            torch.testing.assert_close(state.group_keys[:groups], oracle_groups, rtol=0, atol=0)
            oracle_tail = cache.get_compression_tail(args.layer)[0, :tail, :cfg.indexer_head_dim]
            torch.testing.assert_close(state.tail[:tail], oracle_tail, rtol=0, atol=0)
            offset = start
            for slot, n in view.writes:
                for buffer, oracle in ((pages.keys, cached.keys), (pages.values, cached.values)):
                    expected_slots = oracle[0, :, offset:offset + n].transpose(0, 1)
                    torch.testing.assert_close(buffer[slot:slot + n], expected_slots, rtol=0, atol=0)
                offset += n
            relative = max_row_error(actual, expected)
            split = max_row_error(actual, whole[start:end]) if whole is not None else 0.
            print(f"range=[{start},{end}) max_abs={(actual - expected).abs().max().item():g} "
                  f"max_row_rel_l2={relative:.6g} whole_vs_chunk={split:.6g}", flush=True)
            if not (relative <= 0.02 and split <= 0.02):
                raise AssertionError("per-token residual relative L2 exceeds 2%")
            if whole is None:
                whole = actual
            start = end


if __name__ == "__main__":
    main()
