"""Load one dense Qwen MLP, optionally sharded across an explicit process group."""
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoConfig

from .qwen_text import MLP
from .tp_weights import load_layer_weights


class TensorParallelMLP(MLP):
    shard_axes = {"gate_proj.weight": 0, "up_proj.weight": 0, "down_proj.weight": 1}

    def __init__(self, cfg, group):
        size = dist.get_world_size(group)
        if size < 1 or cfg.intermediate_size % size:
            raise ValueError("intermediate_size must divide evenly across the TP group")
        super().__init__(cfg, intermediate_size=cfg.intermediate_size // size)
        self.group = group

    def forward(self, x):
        partial = super().forward(x)
        dist.all_reduce(partial, op=dist.ReduceOp.SUM, group=self.group)
        return partial


def load_mlp_layer(directory: Path, layer_index: int, *, group=None, device="cpu") -> MLP:
    """group=None loads the dense reference. Each group member reads its own channel interval."""
    cfg = AutoConfig.from_pretrained(directory, local_files_only=True).get_text_config()
    if cfg.model_type != "qwen3_5_text" or cfg.hidden_act != "silu":
        raise ValueError("expected a dense Qwen text MLP")
    if not 0 <= layer_index < cfg.num_hidden_layers:
        raise ValueError(f"layer index out of range: {layer_index}")
    with torch.device("meta"):
        layer = MLP(cfg) if group is None else TensorParallelMLP(cfg, group)
    rank = 0 if group is None else dist.get_rank(group)
    size = 1 if group is None else dist.get_world_size(group)
    prefix = f"model.language_model.layers.{layer_index}.mlp."
    return load_layer_weights(layer, directory, prefix, TensorParallelMLP.shard_axes, rank, size, device)
