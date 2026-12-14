"""Single-request Qwen4 linear-attention decoder layer, including its optional PLE."""
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from myvllm.cache.gdn_pool import DeltaState

from .qwen4_moe import load_qwen4_moe
from .qwen4_ple import PLEState, load_qwen4_ple
from .qwen4_residual import load_qwen4_residual
from .qwen_text import GatedDeltaNet
from .tp_weights import load_layer_weights


@dataclass(frozen=True)
class Qwen4GDNState:
    gdn: DeltaState
    ple: PLEState | None


class Qwen4GDNDecoderLayer(nn.Module):
    def __init__(self, linear_attn, attn_residual, mlp, mlp_residual, ple=None):
        super().__init__()
        self.linear_attn = linear_attn
        self.attn_hyper_connection = attn_residual
        self.mlp = mlp
        self.mlp_hyper_connection = mlp_residual
        self.ple = ple

    @torch.inference_mode()
    def forward(self, residual: Tensor, token_ids: Tensor,
                state: Qwen4GDNState | None = None) -> tuple[Tensor, Qwen4GDNState]:
        if (residual.ndim != 2 or not len(residual) or token_ids.shape != (len(residual),)
                or token_ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("expected one residual row per token ID")
        if state is not None and (state.ple is None) != (self.ple is None):
            raise ValueError("continuation state must match this layer's PLE configuration")
        ple_state = None
        if self.ple is not None:
            residual, ple_state = self.ple(residual, token_ids, state.ple if state else None)
        x, gates = self.attn_hyper_connection(residual)
        update, gdn = self.linear_attn(x, positions=None, state=state.gdn if state else None)
        residual = self.attn_hyper_connection.inject(residual, update, gates)
        x, gates = self.mlp_hyper_connection(residual)
        residual = self.mlp_hyper_connection.inject(residual, self.mlp(x), gates)
        return residual, Qwen4GDNState(gdn, ple_state)


def load_qwen4_gdn_layer(directory: Path, layer_index: int) -> Qwen4GDNDecoderLayer:
    """Load one linear-attention decoder from an official BF16 or FP8 checkpoint on CPU."""
    config = json.loads((directory / "config.json").read_text())
    cfg = SimpleNamespace(**config.get("text_config", config))
    if (cfg.model_type != "qwen4_moe_text" or not 0 <= layer_index < len(cfg.layer_types)
            or cfg.layer_types[layer_index] != "linear_attention"):
        raise ValueError("expected a Qwen4 GDN decoder layer")
    gate = getattr(cfg, "output_gate_type", None) or cfg.hidden_act
    if (gate not in ("silu", "sigmoid") or cfg.hidden_act != "silu" or cfg.linear_num_key_heads < 1
            or cfg.linear_num_value_heads < 1 or cfg.linear_num_value_heads % cfg.linear_num_key_heads):
        raise ValueError("unsupported Qwen4 GDN activation or head grouping")
    with torch.device("meta"):
        gdn = GatedDeltaNet(cfg, gate_activation=torch.sigmoid if gate == "sigmoid" else F.silu)
    prefix = f"model.language_model.layers.{layer_index}.linear_attn."
    load_layer_weights(gdn, directory, prefix, {}, 0, 1, "cpu")
    ple_layers = getattr(cfg, "ple_layer_ids", None) or []
    return Qwen4GDNDecoderLayer(
        linear_attn=gdn,
        attn_residual=load_qwen4_residual(directory, "attn", layer_index=layer_index),
        mlp=load_qwen4_moe(directory, layer_index),
        mlp_residual=load_qwen4_residual(directory, "mlp", layer_index=layer_index),
        ple=load_qwen4_ple(directory, layer_index) if layer_index + 1 in ple_layers else None,
    ).eval()
