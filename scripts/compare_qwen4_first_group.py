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
from myvllm.models.qwen4_fp8 import FP8Expert
from myvllm.models.qwen4_text import run_layer, stabilize_decoder
from scripts.qwen4_decoder_reference import max_row_error, reference_decoder
from scripts.qwen4_router_trace import capture_router_path, report_router_boundary


def save_routes(storage, i, tokenwise):
    def save(module, args):
        if tokenwise:
            storage.setdefault(i, []).append(args[1])
        else:
            storage[i] = args[1:]  # expert IDs and their routing weights
    return save


def different_top8(actual, expected):
    return (actual.sort().values != expected.sort().values).any(-1).sum().item()


def reference_forward(layer, x, ids, start, cos, sin, cache, tokenwise):
    rows = []
    for part in x.split(1 if tokenwise else x.size(1), dim=1):
        end = start + part.size(1)
        rows.append(layer(part, (cos[:, start:end], sin[:, start:end]),
                          attention_mask=torch.arange(end + 1)[None],
                          ple_input_ids=ids[None, start:end], cache=cache))
        start = end
    return torch.cat(rows, dim=1) if len(rows) > 1 else rows[0]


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tokenwise", action="store_true", help="check each layer against single-token Transformers")
    mode.add_argument("--native", action="store_true", help="compare native matrix kernels with matching HF chunks")
    mode.add_argument("--trace-router", action="store_true",
                      help="run native kernels and trace same-input disagreements at the expert selection boundary")
    args = parser.parse_args()
    native = args.native or args.trace_router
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
    calls = [0] * len(layers)

    def count_expert(index):
        def count(module, inputs):
            calls[index] += 1
        return count

    for i, (layer, ref) in enumerate(zip(layers, oracle)):
        if not native and not args.tokenwise:
            stabilize_decoder(layer)
        if not native:
            for expert in layer.mlp.experts.children():
                if isinstance(expert, FP8Expert):
                    expert.register_forward_pre_hook(count_expert(i))
        layer.mlp.experts.register_forward_pre_hook(save_routes(routes, i, args.tokenwise))
        ref.mlp.experts.register_forward_pre_hook(save_routes(reference_routes, i, not native))

    if args.trace_router:
        traces = [(capture_router_path(layer), capture_router_path(ref)) for layer, ref in zip(layers, oracle)]

    if not native:
        print(f"tokenwise={args.tokenwise} reference=one_token_per_call", flush=True)
    whole_layers = {}
    whole = reference_whole = None
    matched = True
    consistent = True
    model = SimpleNamespace(layers=layers, embed_tokens=embedding)
    for chunks in ([len(ids)], [1, 1, 3, 1, 2, 6, 1]):
        calls[:] = [0] * len(layers)
        pool = PagedKVCache(model, num_blocks=4, block_size=4)
        states = [None] * len(layers)
        cache = DynamicCache(config=cfg)
        errors = [[] for _ in layers]
        route_changes = [0] * len(layers)
        cross_routes = [0] * len(layers)
        cross_errors = [0.] * len(layers)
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
                    actual, states[i] = run_layer(layer, actual, ids[start:end], states[i], views[i],
                                                  start, cos[0], sin[0], tokenwise=args.tokenwise)
                    expected = reference_forward(oracle[i], expected, ids, start, cos, sin, cache, not native)
                    selected = torch.cat(routes.pop(i)) if args.tokenwise else routes[i][0]
                    target_routes = reference_routes[i][0] if native else torch.cat(reference_routes.pop(i))
                    route_changes[i] += different_top8(selected, target_routes)
                    if n == len(ids):
                        whole_layers[i] = actual, selected
                    else:
                        baseline, baseline_routes = whole_layers[i]
                        cross_errors[i] = max(cross_errors[i], max_row_error(actual, baseline[start:end]))
                        cross_routes[i] += different_top8(selected, baseline_routes[start:end])
                        if not native:
                            torch.testing.assert_close(actual, baseline[start:end], rtol=0, atol=0)
                            torch.testing.assert_close(selected, baseline_routes[start:end], rtol=0, atol=0)
                    errors[i].append(max_row_error(actual, expected[0]))
                    # Isolate each layer on the cold whole run with identical incoming residuals.
                    if native and n == len(ids):
                        isolated = isolated_forward(layer, i, reference_input, ids, model, cos[0], sin[0])
                        isolated_route_changes.append(different_top8(routes[i][0], reference_routes[i][0]))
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
        if any(calls):
            print(f"fp8_expert_calls_by_layer={calls}", flush=True)
        if whole is not None:
            print(f"cross_plan_rel_l2_by_layer={cross_errors} cross_plan_top8_changes={cross_routes}", flush=True)
        if same_input_errors:
            print(f"same_input_per_layer={same_input_errors} same_input_top8_changes={isolated_route_changes} "
                  f"fixed_route_error_by_index={fixed_route_errors}",
                  flush=True)
        within_threshold = all(e <= 0.02 for values in errors for e in values)
        matched &= within_threshold and all(e <= 0.02 for e in same_input_errors)
        if not native and any(route_changes):
            raise AssertionError("top-8 routes differ from Transformers")
        consistent &= split <= 0.02
        if whole is None:
            whole, reference_whole = output, target
    print(f"matched_plan_passed={matched} whole_vs_chunks_passed={consistent}", flush=True)
    if not matched:
        raise AssertionError("matched-plan per-token residual relative L2 exceeds 2%")
    if not consistent:
        raise AssertionError("whole vs chunked per-token residual relative L2 exceeds 2%")


if __name__ == "__main__":
    main()
