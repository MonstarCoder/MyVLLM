"""Qwen4 text residual stream mixing and checkpoint loading."""
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .qwen_text import RMSNorm
from .tp_weights import load_layer_weights


class Qwen4GatedResidual(nn.Module):
    def __init__(self, width: int, streams: int, rank: int, eps: float, *, output_mixer=False):
        super().__init__()
        self.streams = streams
        self.width = width
        packed = streams * width
        self.hc_norm = RMSNorm(packed, eps, group_size=width)
        self.input_mix_weight_down = nn.Linear(packed, rank, bias=False)
        self.input_mix_weight_up = nn.Linear(rank, packed, bias=False)
        self.block_inject_weight = None if output_mixer else nn.Linear(packed, streams, bias=False)

    def forward(self, residual: Tensor) -> tuple[Tensor, Tensor | None]:
        """Read one hidden vector and optional write gates from the packed streams."""
        if residual.shape[-1] != self.streams * self.width:
            raise ValueError("expected a packed Qwen4 residual stream")
        normed = self.hc_norm(residual)
        bottleneck = F.silu(self.input_mix_weight_down(normed) / self.streams)
        read_weights = self.input_mix_weight_up(bottleneck).sigmoid()
        mixed = (normed * read_weights).unflatten(-1, (self.streams, self.width)).mean(-2)
        if self.block_inject_weight is None:
            return mixed, None
        gates = 2 * torch.sigmoid(self.block_inject_weight(normed) / self.streams)
        return mixed, gates

    @staticmethod
    def inject(residual: Tensor, update: Tensor, gates: Tensor) -> Tensor:
        """Add the sublayer output to the original streams with per-stream gates."""
        return residual + (update.unsqueeze(-2) * gates.unsqueeze(-1)).flatten(-2)


def load_qwen4_residual(directory: Path, stage: str, *, layer_index: int | None = None,
                        device="cpu") -> Qwen4GatedResidual:
    """Read one attention/MLP residual or the final output mixer from a text checkpoint."""
    config = json.loads((directory / "config.json").read_text())
    cfg = config.get("text_config", config)
    if cfg.get("model_type") != "qwen4_moe_text":
        raise ValueError("expected a Qwen4 MoE text configuration")
    if stage == "output" and layer_index is None:
        prefix = "model.language_model.hyper_connection_mixer."
    elif stage in ("attn", "mlp") and layer_index is not None and 0 <= layer_index < cfg["num_hidden_layers"]:
        prefix = f"model.language_model.layers.{layer_index}.{stage}_hyper_connection."
    else:
        raise ValueError("expected attn/mlp with a valid layer index, or output without an index")
    with torch.device("meta"):
        mixer = Qwen4GatedResidual(cfg["hidden_size"], cfg["hc_count"], cfg["hc_lowrank"],
                                   cfg["rms_norm_eps"], output_mixer=stage == "output")
    return load_layer_weights(mixer, directory, prefix, {}, 0, 1, device)
