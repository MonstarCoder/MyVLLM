"""Load one dense Qwen MLP, optionally sharded across an explicit process group."""
import json
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from transformers import AutoConfig

from .qwen_text import MLP


class TensorParallelMLP(MLP):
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
    width = layer.up_proj.out_features
    rank = 0 if group is None else dist.get_rank(group)
    channels = slice(rank * width, (rank + 1) * width)
    # On CPU a same-device .to() may keep a view into the full mapped parameter.
    # Give real shards compact storage once at load time, including down-projection columns.
    device = torch.device(device)
    copy_slice = device.type == "cpu" and width < cfg.intermediate_size
    prefix = f"model.language_model.layers.{layer_index}.mlp."
    expected = {prefix + key for key in layer.state_dict()}
    index = directory / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
        files = {}
        for name in expected:
            if name not in mapping:
                raise ValueError(f"weight index missing {name}")
            files.setdefault(directory / mapping[name], set()).add(name)
    else:
        files = {shard: expected for shard in directory.glob("*.safetensors")}

    weights = {}
    for shard in sorted(files):
        with safe_open(shard, framework="pt", device="cpu") as file:
            for name in files[shard].intersection(file.keys()):
                key = name.removeprefix(prefix)
                tensor = file.get_slice(name)
                down = key == "down_proj.weight"
                shape = (cfg.hidden_size, cfg.intermediate_size) if down else (cfg.intermediate_size, cfg.hidden_size)
                if key in weights or tuple(tensor.get_shape()) != shape:
                    raise ValueError(f"duplicate or invalid shape for {name}")
                if tensor.get_dtype() not in ("BF16", "F32"):
                    raise ValueError(f"unsupported dtype for {name}")
                part = tensor[:, channels] if down else tensor[channels, :]
                weights[key] = part.to(device=device, copy=copy_slice, memory_format=torch.contiguous_format)
    if len({w.dtype for w in weights.values()}) > 1:
        raise ValueError("MLP projection dtypes differ")
    layer.load_state_dict(weights, strict=True, assign=True)
    return layer.eval().requires_grad_(False)
