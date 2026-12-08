"""Head-parallel Qwen gated attention with rank-local KV state."""
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoConfig

from .qwen_text import GatedAttention
from .tp_weights import load_layer_weights


class TensorParallelAttention(GatedAttention):
    shard_axes = {"q_proj.weight": 0, "k_proj.weight": 0, "v_proj.weight": 0, "o_proj.weight": 1}

    def __init__(self, cfg, group):
        size = dist.get_world_size(group)
        if size < 1 or cfg.num_attention_heads % size or cfg.num_key_value_heads % size:
            raise ValueError("query and KV heads must divide evenly across the TP group")
        if cfg.attention_bias:
            raise ValueError("tensor-parallel attention requires bias-free projections")
        super().__init__(cfg, head_partitions=size)
        self.group = group

    def forward(self, x, positions, state, *, spans=None):
        output, next_state = super().forward(x, positions, state, spans=spans)
        dist.all_reduce(output, group=self.group)
        return output, next_state


def load_attention_layer(directory: Path, layer_index: int, *, group=None, device="cpu") -> GatedAttention:
    cfg = AutoConfig.from_pretrained(directory, local_files_only=True).get_text_config()
    if cfg.model_type != "qwen3_5_text" or not getattr(cfg, "attn_output_gate", True):
        raise ValueError("expected dense Qwen text with gated attention")
    if not 0 <= layer_index < cfg.num_hidden_layers or cfg.layer_types[layer_index] != "full_attention":
        raise ValueError(f"expected a full_attention layer at index {layer_index}")
    if cfg.num_key_value_heads < 1 or cfg.num_attention_heads % cfg.num_key_value_heads:
        raise ValueError("expected whole query groups for each KV head")
    with torch.device("meta"):
        layer = GatedAttention(cfg) if group is None else TensorParallelAttention(cfg, group)
    rank = 0 if group is None else dist.get_rank(group)
    size = 1 if group is None else dist.get_world_size(group)
    prefix = f"model.language_model.layers.{layer_index}.self_attn."
    return load_layer_weights(layer, directory, prefix, TensorParallelAttention.shard_axes, rank, size, device)
