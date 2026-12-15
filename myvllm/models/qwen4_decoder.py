"""Single-request Qwen4 text decoder layers."""
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from myvllm.cache.gdn_pool import DeltaState
from myvllm.cache.paged_kv import CPUPageView

from .qwen4_gdn import Qwen4DeltaRule
from .qwen4_moe import load_qwen4_moe
from .qwen4_ple import PLEState, load_qwen4_ple
from .qwen4_qsa import QSAIndexState, load_qwen4_attention
from .qwen4_residual import load_qwen4_residual
from .qwen_text import GatedDeltaNet
from .tp_weights import load_layer_weights


@dataclass(frozen=True)
class Qwen4GDNState:
    gdn: DeltaState
    ple: PLEState | None


class _Qwen4DecoderLayer(nn.Module):
    def __init__(self, attn_residual, mlp, mlp_residual):
        super().__init__()
        self.attn_hyper_connection = attn_residual
        self.mlp = mlp
        self.mlp_hyper_connection = mlp_residual

    def finish(self, residual, update, gates):
        residual = self.attn_hyper_connection.inject(residual, update, gates)
        x, gates = self.mlp_hyper_connection(residual)
        return self.mlp_hyper_connection.inject(residual, self.mlp(x), gates)


class Qwen4GDNDecoderLayer(_Qwen4DecoderLayer):
    layer_type = "linear_attention"

    def __init__(self, linear_attn, attn_residual, mlp, mlp_residual, ple=None):
        super().__init__(attn_residual, mlp, mlp_residual)
        self.linear_attn = linear_attn
        self.stable = False
        self.ple = ple

    @torch.inference_mode()
    def forward(self, residual: Tensor, token_ids: Tensor,
                state: Qwen4GDNState | None = None) -> tuple[Tensor, Qwen4GDNState]:
        residual, update, gates, state = self.advance(residual, token_ids, state)
        return self.finish(residual, update, gates), state

    def advance(self, residual, token_ids, state):
        """Advance PLE and GDN alone, also used to restore a verified prefix."""
        if (residual.ndim != 2 or not len(residual) or token_ids.shape != (len(residual),)
                or token_ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("expected one residual row per token ID")
        if state is not None and (state.ple is None) != (self.ple is None):
            raise ValueError("continuation state must match this layer's PLE configuration")
        ple_state = None
        if self.ple is not None:
            residual, ple_state = self.ple(residual, token_ids, state.ple if state else None)
        x, gates = self.attn_hyper_connection(residual)
        gdn = state.gdn if state else None
        if self.stable and len(x) > 1:
            # Fix the shape through the entire delta step, including activation
            # and normalization. Recurrence alone still drifts on long spans.
            rows = []
            for row in x.split(1):
                update, gdn = self.linear_attn(row, positions=None, state=gdn)
                rows.append(update)
            update = torch.cat(rows)
        else:
            update, gdn = self.linear_attn(x, positions=None, state=gdn)
        return residual, update, gates, Qwen4GDNState(gdn, ple_state)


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
    gdn.kernels = Qwen4DeltaRule()
    ple_layers = getattr(cfg, "ple_layer_ids", None) or []
    return Qwen4GDNDecoderLayer(
        linear_attn=gdn,
        attn_residual=load_qwen4_residual(directory, "attn", layer_index=layer_index),
        mlp=load_qwen4_moe(directory, layer_index),
        mlp_residual=load_qwen4_residual(directory, "mlp", layer_index=layer_index),
        ple=load_qwen4_ple(directory, layer_index) if layer_index + 1 in ple_layers else None,
    ).eval()


class Qwen4QSADecoderLayer(_Qwen4DecoderLayer):
    layer_type = "full_attention"

    def __init__(self, self_attn, attn_residual, mlp, mlp_residual):
        super().__init__(attn_residual, mlp, mlp_residual)
        self.self_attn = self_attn

    @torch.inference_mode()
    def forward(self, residual: Tensor, state: QSAIndexState, pages: CPUPageView,
                cos: Tensor, sin: Tensor) -> Tensor:
        x, gates = self.attn_hyper_connection(residual)
        update, tail = self.self_attn.prepare(x, state, pages, cos, sin)
        output = self.finish(residual, update, gates)
        state.commit(tail, state.length + len(residual))
        return output


def load_qwen4_qsa_layer(directory: Path, layer_index: int) -> Qwen4QSADecoderLayer:
    """Load one paged QSA decoder from a BF16 or FP8 text checkpoint on CPU."""
    return Qwen4QSADecoderLayer(
        self_attn=load_qwen4_attention(directory, layer_index),
        attn_residual=load_qwen4_residual(directory, "attn", layer_index=layer_index),
        mlp=load_qwen4_moe(directory, layer_index),
        mlp_residual=load_qwen4_residual(directory, "mlp", layer_index=layer_index),
    ).eval()
