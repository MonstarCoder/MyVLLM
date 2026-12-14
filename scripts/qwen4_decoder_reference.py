"""Independent checkpoint loading and residual comparison for Qwen4 decoder experiments."""
import json

import torch
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

from scripts.compare_qwen4_moe import fp8_reference_weights
from scripts.compare_qwen4_ple import reference_layer as reference_ple


def reference_decoder(path, cfg, i, tokens):
    with torch.device("meta"):
        ref = Qwen4MoeTextDecoderLayer(cfg, i)
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"model.language_model.layers.{i}."
    for name, module in ref.named_children():
        if name == "ple":
            ref.ple, _, _ = reference_ple(path, cfg, i, tokens)
        elif name == "mlp" and prefix + "mlp.experts.0.gate_proj.weight_scale_inv" in index:
            module.load_state_dict(fp8_reference_weights(path, prefix + "mlp.", cfg), assign=True)
        else:
            weights = {}
            for key in module.state_dict():
                full_name = prefix + name + "." + key
                with safe_open(path / index[full_name], framework="pt", device="cpu") as handle:
                    weights[key] = handle.get_tensor(full_name)
            module.load_state_dict(weights, assign=True)
    return ref.eval()


def max_row_error(actual, target):
    delta = (actual.float() - target.float()).flatten(1).norm(dim=-1)
    return (delta / target.float().flatten(1).norm(dim=-1).clamp_min(1e-12)).max().item()
