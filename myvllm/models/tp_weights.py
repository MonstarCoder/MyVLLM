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


def read_tp_weight(name, tensor, local_shape, axis, packed_widths, rank, size, device):
    shape = list(local_shape)
    indices = [slice(None)] * len(shape)
    sharded = axis is not None and size > 1
    if sharded:
        width = shape[axis]
        indices[axis] = slice(rank * width, (rank + 1) * width)
        shape[axis] *= size
    if packed_widths and (axis != 0 or sum(packed_widths) != local_shape[0]):
        raise ValueError(f"invalid packed row widths for {name}")
    if list(tensor.get_shape()) != shape or tensor.get_dtype() not in ("BF16", "F32"):
        raise ValueError(f"invalid shape or dtype for {name}")
    if sharded and packed_widths:
        return _read_packed_rows(tensor, local_shape, packed_widths, rank, size, device)
    part = tensor[tuple(indices)]
    return part.to(device=device, copy=sharded and device.type == "cpu",
                   memory_format=torch.contiguous_format)


def layer_weight_files(directory, names):
    """Group requested checkpoint keys by shard, with an unindexed fallback."""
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
    return files


def load_layer_weights(layer, directory, prefix, shard_axes, rank, size, device, *, packed_rows=None):
    """Read rank-local slices. Packed rows specify consecutive segments by local width."""
    packed_rows = packed_rows or {}
    params = dict(layer.named_parameters())
    names = {prefix + key for key in params}
    files = layer_weight_files(directory, names)
    device = torch.device(device)
    weights = {}
    for shard in sorted(files):
        with safe_open(shard, framework="pt", device="cpu") as file:
            for name in files[shard].intersection(file.keys()):
                key = name.removeprefix(prefix)
                tensor = file.get_slice(name)
                if key in weights:
                    raise ValueError(f"duplicate weight: {name}")
                weights[key] = read_tp_weight(name, tensor, params[key].shape, shard_axes.get(key),
                                              packed_rows.get(key), rank, size, device)
    if len({weight.dtype for weight in weights.values()}) > 1:
        raise ValueError(f"parameter dtypes differ in {prefix}")
    layer.load_state_dict(weights, strict=True, assign=True)
    return layer.eval().requires_grad_(False)
