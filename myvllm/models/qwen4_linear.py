"""CPU projections with a fixed reduction order across Qwen4 prefill and decode."""
import torch
from torch import nn
from torch.nn import functional as F


def row_linear(x, weight, bias=None):
    """Use the same BF16 matrix shape as a single decode, reusing the weight for all rows."""
    if x.dtype != torch.bfloat16 or x.ndim != 2 or len(x) <= 1:
        return F.linear(x, weight, bias)
    return torch.cat([F.linear(row, weight, bias) for row in x.split(1)])


class RowLinear(nn.Linear):
    def forward(self, x):
        return row_linear(x, self.weight, self.bias)
