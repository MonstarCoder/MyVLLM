"""Compare Qwen4 text logits on the same FP8 weights and teacher-forced token IDs."""
import argparse
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from myvllm.cache.paged_kv import PagedKVCache
from myvllm.models.qwen4_qsa import QSAIndexer
from myvllm.models.qwen4_text import load_qwen4_text
from scripts.qwen4_decoder_reference import max_row_error, reference_decoder


def reference(path, cfg, ids, plans):
    """Keep only one layer of dequantized Transformers experts resident across replays."""
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]

    def read(key):
        with safe_open(path / index[key], framework="pt", device="cpu") as shard:
            return shard.get_tensor(key)

    embedding = read("model.language_model.embed_tokens.weight")
    x = embedding[ids].repeat(1, cfg.hc_count)
    cos, sin = hf.Qwen4MoeTextRotaryEmbedding(cfg)(x, torch.arange(len(ids))[None])
    residuals = [x] * len(plans)
    caches = [DynamicCache(config=cfg) for _ in plans]
    counts = torch.arange(len(ids) + 1)[None]
    selections = {}
    first_sparse = cfg.indexer_budget + cfg.indexer_compress_ratio
    stable = partial(hf.select_topk_indices, deterministic=True)
    with patch.object(hf, "select_topk_indices", stable):
        for i in range(cfg.num_hidden_layers):
            layer = reference_decoder(path, cfg, i, ids)
            if len(ids) >= first_sparse and hasattr(layer, "self_attn"):
                # Only the two boundary queries need selection. Avoid retaining the dense prefix.
                def capture(module, inputs, output):
                    if end >= first_sparse:
                        selections[i, end] = output[0, -1].sort().values

                layer.self_attn.indexer.register_forward_hook(capture)
            for j, plan in enumerate(plans):
                rows, start = [], 0
                for size in plan:
                    end = start + size
                    span = slice(start, end)
                    rows.append(layer(residuals[j][None, span], (cos[:, span], sin[:, span]),
                                      attention_mask=counts[:, :end + 1], ple_input_ids=ids[None, span],
                                      cache=caches[j])[0])
                    start = end
                residuals[j] = torch.cat(rows)
            del layer
            if (i + 1) % 4 == 0:
                print(f"reference layers={i+1}/{cfg.num_hidden_layers}", flush=True)

    with torch.device("meta"):
        mixer = hf.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    mixer.load_state_dict({k: read("model.language_model.hyper_connection_mixer." + k)
                           for k in mixer.state_dict()}, assign=True)
    head = embedding if cfg.tie_word_embeddings else read("lm_head.weight")
    logits = [[torch.nn.functional.linear(mixer(part), head) for part in values.split(plan)]
              for values, plan in zip(residuals, plans)]
    return logits, selections


def checked_forward(model, tokens, start, states, pages, selections):
    end = start + len(tokens)
    if not selections or end < min(position for _, position in selections):
        return model(tokens, start, states, pages)

    layers = {layer.self_attn.indexer: i for i, layer in enumerate(model.layers)
              if layer.layer_type == "full_attention"}
    prepare = QSAIndexer.prepare

    def check(indexer, *args, **kwargs):
        indices, tail = prepare(indexer, *args, **kwargs)
        i = layers[indexer]
        expected = selections.pop((i, end))
        torch.testing.assert_close(indices.sort().values, expected[None], rtol=0, atol=0,
                                   msg=lambda error: f"layer={i} position={end-1} {error}")
        return indices, tail

    with patch.object(QSAIndexer, "prepare", check):
        result = model(tokens, start, states, pages)
    print(f"position={end-1} matched_qsa_layers={len(layers)}", flush=True)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--native", action="store_true", help="compare native matrix kernels to matching HF chunks")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tokenwise", action="store_true", help="compare every short plan to single-token Transformers")
    mode.add_argument("--sparse", action="store_true", help="prefill through the first excluded group, then decode")
    args = parser.parse_args()
    if args.native and args.tokenwise:
        parser.error("--native and --tokenwise are mutually exclusive")
    cfg = Qwen4MoeTextConfig.from_pretrained(args.model, local_files_only=True)
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    ids = torch.tensor([7, 13, 5, 19, 7, cfg.eos_token_id, 7, 13, 5, 23, 29, 31, 5, 7, 13])
    if args.sparse:
        size = cfg.indexer_budget + cfg.indexer_compress_ratio
        ids = ids.repeat(size // len(ids) + 1)[:size + 1]
        plans = [[size, 1]]
        if not args.native:
            plans.append([size - 1, 1, 1])
    else:
        plans = [[15], [13, 1, 1], [2, 11, 1, 1]]
    if not args.native:
        print(f"tokenwise={args.tokenwise} reference=one_token_per_call", flush=True)
        # The native HF batch is also sensitive to cuts. Keep that measurement
        # visible alongside the fixed reference on the short experiment.
        diagnostic = [] if args.tokenwise or args.sparse else plans
        targets, selections = reference(args.model, cfg, ids, [[1] * len(ids), *diagnostic])
        single = torch.cat(targets[0])
        for plan, native in zip(diagnostic, targets[1:]):
            drift = max_row_error(torch.cat(native), single)
            print(f"chunks={plan} hf_native_vs_single={drift:.6g}", flush=True)
        targets = [single.split(plan) for plan in plans]
    else:
        targets, selections = reference(args.model, cfg, ids, plans)
    model = load_qwen4_text(args.model, tokenwise=args.tokenwise, native=args.native)
    block_size = 256 if args.sparse else 4
    cache = PagedKVCache(model, num_blocks=(len(ids) + block_size - 1) // block_size, block_size=block_size)
    # Transformers normalizes "full_attention" to "indexed_attention".
    # Check against the actual MyVLLM layers so zero observations cannot pass.
    qsa_layers = sum(layer.layer_type == "full_attention" for layer in model.layers)
    if args.sparse and (not qsa_layers or len(selections) != 2 * qsa_layers):
        raise AssertionError("missing reference QSA selections")
    baseline = None
    passed = True
    for plan, expected in zip(plans, targets):
        pending = selections.copy()
        states, start = (), 0
        initial = baseline is None
        if initial:
            baseline = targets[0][0].new_empty(len(ids), model.lm_head.out_features)
        for size, target in zip(plan, expected):
            end = start + size
            with cache.reserve(0, start, size, ()) as pages:
                hidden, states = checked_forward(model, ids[start:end], start, states, pages, pending)
                logits = model.lm_head(hidden)
            relative = max_row_error(logits, target)
            absolute = (logits.float() - target.float()).abs().max().item()
            changed = (logits.argmax(-1) != target.argmax(-1)).sum().item()
            print(f"chunks={plan} range=[{start},{end}) max_abs={absolute:g} "
                  f"max_row_rel_l2={relative:.6g} top1_changes={changed}", flush=True)
            if initial:
                baseline[start:end].copy_(logits)
            elif not args.native:
                torch.testing.assert_close(logits, baseline[start:end], rtol=0, atol=0)
            elif start == 2:
                cross = max_row_error(logits[:1], baseline[2:3])
                ref_cross = max_row_error(target[:1], targets[0][0][2:3])
                print(f"position=2 whole_vs_chunks={cross:.6g} reference_whole_vs_chunks={ref_cross:.6g}")
            passed &= relative <= 0.02
            start = end
        cache.release(0)
        if start != len(ids) or pending:
            raise AssertionError("incomplete token or QSA coverage")
        if not args.native and not initial:
            print(f"chunks={plan} matched_baseline_rows={start}", flush=True)
    if not passed:
        raise AssertionError("per-token logit relative L2 exceeds 2%")


if __name__ == "__main__":
    main()
