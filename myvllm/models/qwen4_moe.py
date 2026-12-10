"""Qwen4 single-rank MoE reference with packed BF16 expert weights."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .qwen_text import MLP
from .tp_weights import load_layer_weights


class RoutedExperts(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        experts, hidden, width = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(experts, 2 * width, hidden))
        self.down_proj = nn.Parameter(torch.empty(experts, hidden, width))

    def forward(self, tokens: Tensor, indices: Tensor, weights: Tensor) -> Tensor:
        expert_ids, order = indices.flatten().sort()
        active, counts = torch.unique_consecutive(expert_ids, return_counts=True)
        rows = order // indices.size(-1)
        scores = weights.flatten()[order]
        result = torch.zeros_like(tokens)
        offset = 0
        for expert, count in zip(active.tolist(), counts.tolist()):
            token_rows = rows.narrow(0, offset, count)
            gate, up = F.linear(tokens[token_rows], self.gate_up_proj[expert]).chunk(2, dim=-1)
            values = F.linear(F.silu(gate) * up, self.down_proj[expert])
            result.index_add_(0, token_rows, values * scores[offset:offset + count, None])
            offset += count
        return result


class Qwen4MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.hidden_act != "silu" or not 1 <= cfg.num_experts_per_tok <= cfg.num_experts:
            raise ValueError("expected SiLU and a valid routed expert count")
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = getattr(cfg, "norm_topk_prob", True)
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.experts = RoutedExperts(cfg)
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


def load_qwen4_moe(directory: Path, layer_index: int, *, device="cpu") -> Qwen4MoE:
    """Load a single BF16 reference layer from a local Qwen4 checkpoint."""
    config = json.loads((directory / "config.json").read_text())
    cfg = SimpleNamespace(**config.get("text_config", config))
    if cfg.model_type != "qwen4_moe_text" or not 0 <= layer_index < cfg.num_hidden_layers:
        raise ValueError("expected a Qwen4 MoE text configuration and valid layer index")
    if config.get("quantization_config"):
        raise ValueError("the MoE reference loader requires the unquantized checkpoint")
    with torch.device("meta"):
        layer = Qwen4MoE(cfg)
    prefix = f"model.language_model.layers.{layer_index}.mlp."
    return load_layer_weights(layer, directory, prefix, {}, 0, 1, device)
