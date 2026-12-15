"""Replay real token embeddings through Qwen4 decoder layers 0–3."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

from myvllm.cache.paged_kv import PagedKVCache
from myvllm.models.qwen4_decoder import load_qwen4_gdn_layer, load_qwen4_qsa_layer
from scripts.qwen4_decoder_reference import max_row_error, reference_decoder
from scripts.qwen4_router_trace import capture_router_path, report_router_boundary


def save_routes(storage, i):
    def save(module, args):
        storage[i] = args[1:]  # expert IDs and their routing weights
    return save


def different_top8(actual, expected):
    return (actual[0].sort().values != expected[0].sort().values).any(-1).sum().item()


def isolated_forward(layer, i, residual, ids, model, cos, sin):
    if layer.layer_type == "linear_attention":
        output, _ = layer(residual, ids)
        return output
    state = layer.self_attn.indexer.new_state(len(ids))
    pool = PagedKVCache(model, num_blocks=4, block_size=4)
    with pool.reserve(0, 0, len(ids), ()) as views:
        return layer(residual, state, views[i], cos, sin)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--trace-router", action="store_true",
                        help="trace same-input disagreements at the expert selection boundary")
    args = parser.parse_args()
    cfg = Qwen4MoeTextConfig.from_pretrained(args.model, local_files_only=True)
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    ids = torch.tensor([7, 13, 5, 19, 7, cfg.eos_token_id, 7, 13, 5, 23, 29, 31, 5, 7, 13])
    index = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    name = "model.language_model.embed_tokens.weight"
    with safe_open(args.model / index[name], framework="pt", device="cpu") as shard:
        embedding = torch.nn.Embedding.from_pretrained(shard.get_tensor(name))
    x = embedding(ids).repeat(1, cfg.hc_count)
    cos, sin = Qwen4MoeTextRotaryEmbedding(cfg)(x, torch.arange(len(ids))[None])
    layers = [load_qwen4_gdn_layer(args.model, i) for i in range(3)] + [load_qwen4_qsa_layer(args.model, 3)]
    oracle = [reference_decoder(args.model, cfg, i, ids) for i in range(4)]
    routes, reference_routes = {}, {}
    for i, (layer, ref) in enumerate(zip(layers, oracle)):
        layer.mlp.experts.register_forward_pre_hook(save_routes(routes, i))
        ref.mlp.experts.register_forward_pre_hook(save_routes(reference_routes, i))

    if args.trace_router:
        traces = [(capture_router_path(layer), capture_router_path(ref)) for layer, ref in zip(layers, oracle)]

    whole = reference_whole = None
    passed = True
    model = SimpleNamespace(layers=layers, embed_tokens=embedding)
    for chunks in ([len(ids)], [1, 1, 3, 1, 2, 6, 1]):
        pool = PagedKVCache(model, num_blocks=4, block_size=4)
        gdn_states = [None] * 3
        index_state = layers[3].self_attn.indexer.new_state(len(ids))
        cache = DynamicCache(config=cfg)
        errors = [[] for _ in layers]
        route_changes = [0] * len(layers)
        outputs, references = [], []
        same_input_errors, isolated_route_changes, fixed_route_errors = [], [], {}
        start = 0
        for n in chunks:
            end = start + n
            actual = x[start:end]
            expected = actual[None]
            with pool.reserve(0, start, n, ()) as views:
                for i, layer in enumerate(layers):
                    reference_input = expected[0]
                    if i < 3:
                        actual, gdn_states[i] = layer(actual, ids[start:end], gdn_states[i])
                    else:
                        actual = layer(actual, index_state, views[i], cos[0], sin[0])
                    expected = oracle[i](expected, (cos[:, start:end], sin[:, start:end]),
                                         attention_mask=torch.arange(end + 1)[None],
                                         ple_input_ids=ids[None, start:end], cache=cache)
                    errors[i].append(max_row_error(actual, expected[0]))
                    route_changes[i] += different_top8(routes[i], reference_routes[i])
                    # Isolate each layer on the cold whole run with identical incoming residuals.
                    if n == len(ids):
                        isolated = isolated_forward(layer, i, reference_input, ids, model, cos[0], sin[0])
                        isolated_route_changes.append(different_top8(routes[i], reference_routes[i]))
                        same_input_errors.append(max_row_error(isolated, expected[0]))
                        if isolated_route_changes[-1]:
                            if args.trace_router:
                                report_router_boundary(i, ids, layer.mlp, oracle[i].mlp, *traces[i],
                                                       routes[i], reference_routes[i])
                            # Diagnostic only. Keep the hidden input, substitute oracle IDs and weights.
                            def fixed_routes(module, args):
                                return args[0], *reference_routes[i]
                            with layer.mlp.experts.register_forward_pre_hook(fixed_routes):
                                fixed = isolated_forward(layer, i, reference_input, ids, model, cos[0], sin[0])
                            fixed_route_errors[i] = max_row_error(fixed, expected[0])
            outputs.append(actual)
            references.append(expected[0])
            start = end
        output = torch.cat(outputs)
        split = 0. if whole is None else max_row_error(output, whole)
        target = torch.cat(references)
        ref_split = 0. if reference_whole is None else max_row_error(target, reference_whole)
        print(f"chunks={chunks} max_row_rel_l2_by_layer={[max(e) for e in errors]} "
              f"top8_set_changes_by_layer={route_changes} whole_vs_chunks={split:.6g} "
              f"reference_whole_vs_chunks={ref_split:.6g}", flush=True)
        if same_input_errors:
            print(f"same_input_per_layer={same_input_errors} same_input_top8_changes={isolated_route_changes} "
                  f"fixed_route_error_by_index={fixed_route_errors}",
                  flush=True)
        within_threshold = all(e <= 0.02 for values in errors for e in values)
        passed = passed and within_threshold and split <= 0.02 and all(e <= 0.02 for e in same_input_errors)
        if whole is None:
            whole, reference_whole = output, target
    if not passed:
        raise AssertionError("first group did not meet the 2% per-token residual threshold")


if __name__ == "__main__":
    main()
