"""Qwen4 single-rank MoE reference with BF16 or block-scaled FP8 expert weights."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .qwen4_fp8 import FP8Expert, load_fp8_layer_weights
from .qwen4_linear import row_linear
from .qwen_text import MLP
from .tp_weights import load_layer_weights


class RoutedExperts(nn.Module):
    def __init__(self, cfg, *, fp8=False):
        super().__init__()
        experts, hidden, width = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
        self.fp8 = fp8
        self.stable = False
        if fp8:
            for index in range(experts):
                self.add_module(str(index), FP8Expert(hidden, width))
            return
        self.gate_up_proj = nn.Parameter(torch.empty(experts, 2 * width, hidden))
        self.down_proj = nn.Parameter(torch.empty(experts, hidden, width))

    def project(self, expert: int, tokens: Tensor) -> Tensor:
        if self.fp8:
            return self.get_submodule(str(expert))(tokens)
        project = row_linear if self.stable else F.linear
        gate, up = project(tokens, self.gate_up_proj[expert]).chunk(2, dim=-1)
        return project(F.silu(gate) * up, self.down_proj[expert])

    def forward(self, tokens: Tensor, indices: Tensor, weights: Tensor) -> Tensor:
        # Transformers groups by expert, then top-k slot, then token. Keep that
        # row order even when a BF16 matmul uses a different kernel for its tail.
        expert_ids, order = indices.T.flatten().sort(stable=True)
        active, counts = torch.unique_consecutive(expert_ids, return_counts=True)
        rows = order % len(tokens)
        scores = weights[rows, order // len(tokens)]
        result = torch.zeros_like(tokens)
        offset = 0
        for expert, count in zip(active.tolist(), counts.tolist()):
            token_rows = rows.narrow(0, offset, count)
            values = self.project(expert, tokens[token_rows])
            result.index_add_(0, token_rows, values * scores[offset:offset + count, None])
            offset += count
        return result


class Qwen4MoE(nn.Module):
    def __init__(self, cfg, *, fp8=False):
        super().__init__()
        if cfg.hidden_act != "silu" or not 1 <= cfg.num_experts_per_tok <= cfg.num_experts:
            raise ValueError("expected SiLU and a valid routed expert count")
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = getattr(cfg, "norm_topk_prob", True)
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.experts = RoutedExperts(cfg, fp8=fp8)
        self.shared_expert = MLP(cfg, intermediate_size=cfg.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(cfg.hidden_size, 1, bias=False)

    def route(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        logits = self.gate(tokens)
        weights, indices = logits.softmax(dim=-1, dtype=torch.float32).topk(self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights.to(logits.dtype), indices

    def forward(self, x: Tensor) -> Tensor:
        tokens = x.reshape(-1, x.shape[-1])
        weights, indices = self.route(tokens)
        routed = self.experts(tokens, indices, weights)
        shared = self.shared_expert(tokens) * self.shared_expert_gate(tokens).sigmoid()
        return (routed + shared).reshape_as(x)


def load_qwen4_moe(directory: Path, layer_index: int, *, device="cpu", mtp=False) -> Qwen4MoE:
    """Load one reference MoE layer in the checkpoint storage precision."""
    config = json.loads((directory / "config.json").read_text())
    cfg = SimpleNamespace(**config.get("text_config", config))
    if cfg.model_type != "qwen4_moe_text" or not 0 <= layer_index < cfg.num_hidden_layers:
        raise ValueError("expected a Qwen4 MoE text configuration and valid layer index")
    quant = config.get("quantization_config") or None
    if quant is not None and not (
        quant.get("quant_method") == "fp8" and quant.get("weight_block_size") == [128, 128]
        and quant.get("activation_scheme") == "dynamic" and not quant.get("weight_per_tensor")
        and not quant.get("act_per_tensor")
    ):
        raise ValueError("expected dynamic block FP8 with 128 x 128 weights")
    with torch.device("meta"):
        layer = Qwen4MoE(cfg, fp8=quant is not None)
    root = "mtp" if mtp else "model.language_model"
    prefix = f"{root}.layers.{layer_index}.mlp."
    if quant is not None:
        return load_fp8_layer_weights(layer, directory, prefix, device)
    return load_layer_weights(layer, directory, prefix, {}, 0, 1, device)
