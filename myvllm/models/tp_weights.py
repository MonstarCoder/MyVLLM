"""Load rank-local parameters of a single tensor-parallel layer."""
import json

import torch
from safetensors import safe_open


def load_layer_weights(layer, directory, prefix, shard_axes, rank, size, device):
    """Read contiguous intervals along each sharded axis. Other weights are replicated."""
    params = dict(layer.named_parameters())
    names = {prefix + key for key in params}
    index = directory / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
        files = {}
        for name in names:
            if name not in mapping:
                raise ValueError(f"weight index missing {name}")
            files.setdefault(directory / mapping[name], set()).add(name)
    else:
        files = {shard: names for shard in directory.glob("*.safetensors")}

    device = torch.device(device)
    weights = {}
    for shard in sorted(files):
        with safe_open(shard, framework="pt", device="cpu") as file:
            for name in files[shard].intersection(file.keys()):
                key = name.removeprefix(prefix)
                tensor = file.get_slice(name)
                shape = list(params[key].shape)
                indices = [slice(None)] * len(shape)
                sharded = key in shard_axes and size > 1
                if sharded:
                    axis = shard_axes[key]
                    width = shape[axis]
                    indices[axis] = slice(rank * width, (rank + 1) * width)
                    shape[axis] *= size
                if key in weights or list(tensor.get_shape()) != shape:
                    raise ValueError(f"duplicate or invalid shape for {name}")
                if tensor.get_dtype() not in ("BF16", "F32"):
                    raise ValueError(f"unsupported dtype for {name}")
                part = tensor[tuple(indices)]
                weights[key] = part.to(device=device, copy=sharded and device.type == "cpu",
                                       memory_format=torch.contiguous_format)
    if len({weight.dtype for weight in weights.values()}) > 1:
        raise ValueError(f"parameter dtypes differ in {prefix}")
    layer.load_state_dict(weights, strict=True, assign=True)
    return layer.eval().requires_grad_(False)
