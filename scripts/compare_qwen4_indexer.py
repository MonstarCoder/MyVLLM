"""Compare visible logical token sets with the Transformers QSA indexer, at each append."""
import argparse
from pathlib import Path
from functools import partial
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as reference
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextQSAIndexer, Qwen4MoeTextRotaryEmbedding

from myvllm.models.qwen4_qsa import load_qwen4_indexer


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--layer", type=int, default=3)
    args = parser.parse_args()
    cfg = Qwen4MoeTextConfig.from_pretrained(args.model, local_files_only=True)
    indexer = load_qwen4_indexer(args.model, args.layer)
    ref = Qwen4MoeTextQSAIndexer(cfg, args.layer).eval()
    ref.load_state_dict(indexer.state_dict(), assign=True)
    chunks_with_decode = [3, cfg.indexer_budget - 3, cfg.indexer_compress_ratio, 1, 64, 1]
    length = sum(chunks_with_decode)
    x = torch.randn(length, cfg.hidden_size, generator=torch.Generator().manual_seed(42)).bfloat16()
    cos, sin = Qwen4MoeTextRotaryEmbedding(cfg)(x, torch.arange(length)[None, :])
    whole = None
    stable_topk = partial(reference.select_topk_indices, deterministic=True)
    for chunks in ([length], chunks_with_decode):
        state = indexer.new_state(length)
        cache = DynamicCache(config=cfg)
        start = 0
        for n in chunks:
            end = start + n
            result = indexer(x[start:end], state, cos[0], sin[0])
            with patch.object(reference, "select_topk_indices", stable_topk):
                expected = ref(x[None, start:end], (cos[:, start:end], sin[:, start:end]),
                               torch.arange(end + 1)[None, :], cache=cache)[0]
            # Compare sets per query while preserving duplicates and checking padding.
            result = torch.nn.functional.pad(result, (0, expected.size(-1) - result.size(-1)), value=-1)
            canonical = result.sort().values
            torch.testing.assert_close(canonical, expected.sort().values, rtol=0, atol=0)
            if whole is None:
                whole = canonical
            else:
                torch.testing.assert_close(canonical, whole[start:end], rtol=0, atol=0)
            start = end
        print(f"chunks={chunks} matched_queries={start} complete_groups={start // indexer.group}")


if __name__ == "__main__":
    main()
