"""Head-parallel Qwen Gated DeltaNet with per-rank conv and recurrent state."""
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoConfig

from .qwen_text import GatedDeltaNet
from .tp_weights import load_layer_weights


class TensorParallelGDN(GatedDeltaNet):
    shard_axes = {"in_proj_qkv.weight": 0, "conv1d.weight": 0, "in_proj_z.weight": 0,
                  "in_proj_a.weight": 0, "in_proj_b.weight": 0, "A_log": 0, "dt_bias": 0,
                  "out_proj.weight": 1}

    def __init__(self, cfg, group):
        size = dist.get_world_size(group)
        if size < 1 or cfg.linear_num_key_heads % size or cfg.linear_num_value_heads % size:
            raise ValueError("key and value heads must divide evenly across the TP group")
        super().__init__(cfg, head_partitions=size)
        self.group = group

    def forward(self, x, positions, state, output=None, *, spans=None, replays=None):
        partial, next_state = super().forward(x, positions, state, output, spans=spans, replays=replays)
        dist.all_reduce(partial, group=self.group)
        return partial, next_state


def packed_gdn_rows(layer):
    key_width = layer.key_heads * layer.key_dim
    widths = (key_width, key_width, layer.value_heads * layer.value_dim)
    return {"in_proj_qkv.weight": widths, "conv1d.weight": widths}


def load_gdn_layer(directory: Path, layer_index: int, *, group=None, device="cpu") -> GatedDeltaNet:
    cfg = AutoConfig.from_pretrained(directory, local_files_only=True).get_text_config()
    if cfg.model_type != "qwen3_5_text":
        raise ValueError("expected a dense Qwen text checkpoint")
    if not 0 <= layer_index < cfg.num_hidden_layers or cfg.layer_types[layer_index] != "linear_attention":
        raise ValueError(f"expected a linear_attention layer at index {layer_index}")
    key_heads = cfg.linear_num_key_heads
    value_heads = cfg.linear_num_value_heads
    if min(key_heads, value_heads) < 1 or value_heads % key_heads:
        raise ValueError("value heads must form whole groups for each key head")
    with torch.device("meta"):
        layer = GatedDeltaNet(cfg) if group is None else TensorParallelGDN(cfg, group)
    rank = 0 if group is None else dist.get_rank(group)
    size = 1 if group is None else dist.get_world_size(group)
    prefix = f"model.language_model.layers.{layer_index}.linear_attn."
    return load_layer_weights(layer, directory, prefix, TensorParallelGDN.shard_axes, rank, size, device,
                              packed_rows=packed_gdn_rows(layer))
