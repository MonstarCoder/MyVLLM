"""Compare text PLE row IDs, request state and residual outputs against Transformers."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextPLELayer
from transformers.integrations.finegrained_fp8 import FP8Embedding

from myvllm.models.qwen4_ple import load_qwen4_ple


def reference_layer(path, cfg, layer_index, tokens):
    prefix = f"model.language_model.layers.{layer_index}.ple."
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]

    def read(key):
        name = prefix + key
        with safe_open(path / index[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    with torch.device("meta"):
        ref = Qwen4MoeTextPLELayer(cfg, layer_index, cfg.ple_layer_ids.index(layer_index + 1))
    name = "ple_embedding.ngram_embedding"
    state = {k: read(k) for k in ref.state_dict() if k != name + ".weight"}
    # Discover just the global rows the HF oracle will read during this replay.
    width = ref.ple_embedding.ngram_embedding.embedding_dim
    ref.ple_embedding.ngram_embedding = torch.nn.Embedding(1, width)
    state[name + ".weight"] = ref.ple_embedding.ngram_embedding.weight
    ref.load_state_dict(state, assign=True)
    captured = []

    def capture(module, args):
        captured.append(args[0])
        return (torch.zeros_like(args[0]),)

    hook = ref.ple_embedding.ngram_embedding.register_forward_pre_hook(capture)
    ref.ple_embedding(tokens[None], None)
    hook.remove()
    ids = captured[0][0]
    unique = ids.unique(sorted=True)
    fp8 = prefix + name + ".weight_scale" in index
    compact = FP8Embedding(len(unique), width) if fp8 else torch.nn.Embedding(len(unique), width, dtype=torch.bfloat16)
    if fp8:
        compact.weight_scale = torch.nn.Parameter(read(name + ".weight_scale"), requires_grad=False)
    # Walk numbered shards in concatenation order independently of MyVLLM's dispatcher.
    start = 0
    for i in range(cfg.split_ngram_parts):
        table = read(f"{name}.shard_{i}.weight")
        stop = start + len(table)
        lo, hi = torch.searchsorted(unique, torch.tensor([start, stop])).tolist()
        if hi > lo:
            compact.weight[lo:hi].copy_(table.index_select(0, unique[lo:hi] - start))
        start = stop
    ref.ple_embedding.ngram_embedding = compact
    seen = []
    def remap(module, args):
        seen.append(args[0][0])
        return (torch.searchsorted(unique, args[0].contiguous()),)
    compact.register_forward_pre_hook(remap)
    return ref.eval(), ids, seen


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    cfg = Qwen4MoeTextConfig.from_pretrained(args.model, local_files_only=True)
    i = cfg.ple_layer_ids[0] - 1
    layer = load_qwen4_ple(args.model, i)
    tokens = torch.tensor([7, 13, 5, 19, 7, layer.ple_embedding.eos, 7, 13, 5, 23, 29, 31, 5, 7, 13])
    residual = torch.randn(len(tokens), cfg.hidden_size * cfg.hc_count,
                           generator=torch.Generator().manual_seed(42)).bfloat16()
    ref, ids, seen = reference_layer(args.model, cfg, i, tokens)
    whole = None
    for chunks in ([len(tokens)], [1, 1, 3, 1, 2, 6, 1]):
        cache = DynamicCache(config=cfg)
        state = None
        start = 0
        outputs = []
        max_error = 0.
        for n in chunks:
            end = start + n
            x, t = residual[start:end], tokens[start:end]
            previous = t.new_full((cfg.ngram_size - 1,), layer.ple_embedding.eos) if state is None else state.token_history
            actual_ids, _ = layer.ple_embedding.row_ids(t, previous)
            actual, state = layer(x, t, state)
            expected = x + ref(x[None], t[None], cache)[0]
            torch.testing.assert_close(actual_ids, ids[start:end], rtol=0, atol=0)
            torch.testing.assert_close(actual_ids, seen.pop(), rtol=0, atol=0)
            torch.testing.assert_close(state.token_history, cache.get_conv_state(i, state_idx=2)[0])
            torch.testing.assert_close(state.conv_history, cache.get_conv_state(i, state_idx=1)[0])
            torch.testing.assert_close(actual, expected)
            outputs.append(actual)
            max_error = max(max_error, (actual - expected).abs().max().item())
            start = end
        output = torch.cat(outputs)
        if whole is None:
            whole = output
        torch.testing.assert_close(output, whole)
        print(f"chunks={chunks} lookup_ids={ids.numel()} distinct_rows={ids.unique().numel()} "
              f"residual_max_abs={max_error:g} whole_vs_chunks_max_abs={(output - whole).abs().max().item():g}")


if __name__ == "__main__":
    main()
