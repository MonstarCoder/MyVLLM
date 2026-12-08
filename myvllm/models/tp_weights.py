"""Load rank-local parameters of a single tensor-parallel layer."""
import json

import torch
from safetensors import safe_open


def _read_packed_rows(tensor, local_shape, local_widths, rank, size, device):
    """Copy this rank's rows of each packed projection directly into the local layout."""
    result = torch.empty(local_shape, device=device,
                         dtype={"BF16": torch.bfloat16, "F32": torch.float32}[tensor.get_dtype()])
    offset = 0
    for width in local_widths:
        start = offset * size + rank * width
        result.narrow(0, offset, width).copy_(tensor[start:start + width])
        offset += width
    return result


def load_layer_weights(layer, directory, prefix, shard_axes, rank, size, device, *, packed_rows=None):
    """Read rank-local slices. Packed rows specify consecutive segments by local width."""
    packed_rows = packed_rows or {}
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
                if key in packed_rows and (shard_axes[key] != 0 or sum(packed_rows[key]) != params[key].shape[0]):
                    raise ValueError(f"invalid packed row widths for {name}")
                if key in weights or list(tensor.get_shape()) != shape:
                    raise ValueError(f"duplicate or invalid shape for {name}")
                if tensor.get_dtype() not in ("BF16", "F32"):
                    raise ValueError(f"unsupported dtype for {name}")
                if sharded and key in packed_rows:
                    weights[key] = _read_packed_rows(tensor, params[key].shape, packed_rows[key], rank, size, device)
                    continue
                part = tensor[tuple(indices)]
                weights[key] = part.to(device=device, copy=sharded and device.type == "cpu",
                                       memory_format=torch.contiguous_format)
    if len({weight.dtype for weight in weights.values()}) > 1:
        raise ValueError(f"parameter dtypes differ in {prefix}")
    layer.load_state_dict(weights, strict=True, assign=True)
    return layer.eval().requires_grad_(False)
