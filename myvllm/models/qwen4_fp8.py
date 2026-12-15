"""Block-scaled E4M3 expert weights and their weight-only numerical reference."""
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .qwen4_linear import row_linear
from .tp_weights import layer_weight_files


class BlockFP8Linear(nn.Module):
    block = 128
    stable = False

    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.register_buffer("weight", torch.empty(outputs, inputs, dtype=torch.float8_e4m3fn))
        grid = ((outputs + self.block - 1) // self.block, (inputs + self.block - 1) // self.block)
        self.register_buffer("weight_scale_inv", torch.empty(grid, dtype=torch.float32))

    def forward(self, x):
        rows, cols = self.weight.shape
        padded_rows, padded_cols = (n * self.block for n in self.weight_scale_inv.shape)
        values = self.weight.float()
        if (rows, cols) != (padded_rows, padded_cols):
            values = F.pad(values, (0, padded_cols - cols, 0, padded_rows - rows))
        blocks = values.view(self.weight_scale_inv.size(0), self.block, -1, self.block)
        blocks.mul_(self.weight_scale_inv[:, None, :, None])
        project = row_linear if self.stable else F.linear
        return project(x, values[:rows, :cols].to(x.dtype))


class FP8Expert(nn.Module):
    def __init__(self, hidden, width):
        super().__init__()
        self.gate_proj = BlockFP8Linear(hidden, width)
        self.up_proj = BlockFP8Linear(hidden, width)
        self.down_proj = BlockFP8Linear(width, hidden)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def load_fp8_layer_weights(layer, directory, prefix, device):
    expected = layer.state_dict()
    files = layer_weight_files(directory, {prefix + key for key in expected})
    weights = {}
    for shard, names in files.items():
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for name in names.intersection(handle.keys()):
                key = name.removeprefix(prefix)
                if key in weights:
                    raise ValueError(f"duplicate weight: {name}")
                tensor = handle.get_tensor(name)
                dtype = expected[key].dtype if key.startswith("experts.") else torch.bfloat16
                if tensor.shape != expected[key].shape or tensor.dtype != dtype:
                    raise ValueError(f"invalid shape or dtype for {name}")
                weights[key] = tensor.to(device)
    layer.load_state_dict(weights, strict=True, assign=True)
    return layer.eval().requires_grad_(False)
