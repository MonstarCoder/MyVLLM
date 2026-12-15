"""Qwen4 text-only CPU inference with request-local GDN, PLE and QSA state."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import Tensor, nn

from .qwen4_decoder import Qwen4GDNState, load_qwen4_gdn_layer, load_qwen4_qsa_layer
from .qwen4_fp8 import BlockFP8Linear
from .qwen4_linear import RowLinear
from .qwen4_qsa import QSAIndexState
from .qwen4_residual import load_qwen4_residual
from .tp_weights import load_layer_weights


Qwen4State = tuple[Qwen4GDNState | QSAIndexState, ...]


def run_layer(layer, residual, token_ids, previous, pages, position, cos, sin, *, tokenwise):
    """Advance one layer inside a single reservation, keeping its committed prefix intact."""
    linear = layer.layer_type == "linear_attention"
    state = previous if linear else layer.self_attn.indexer.stage(previous, position, position + len(token_ids))
    if not tokenwise or len(token_ids) == 1:
        if linear:
            return layer(residual, token_ids, state)
        return layer(residual, state, pages, cos, sin), state

    rows = []
    for j, row in enumerate(residual.split(1)):
        if linear:
            output, state = layer(row, token_ids[j:j+1], state)
        else:
            # Earlier rows of this append are already visible to this query.
            output = layer(row, state, pages.span(j, 1), cos, sin)
        rows.append(output)
    return torch.cat(rows), state


def use_row_projections(module):
    """Replace only this model's CPU projections, sharing the loaded parameters."""
    for name, child in module.named_children():
        if type(child) is nn.Linear:
            projection = RowLinear(child.in_features, child.out_features, bias=False, device="meta")
            projection.weight, projection.bias = child.weight, child.bias
            setattr(module, name, projection)
        elif isinstance(child, BlockFP8Linear):
            child.stable = True
        else:
            use_row_projections(child)


def stabilize_decoder(layer):
    use_row_projections(layer)
    layer.mlp.experts.stable = True
    if layer.layer_type == "linear_attention":
        layer.stable = True
    else:
        layer.self_attn.indexer.stable = True
    return layer.eval()


class Qwen4Text(nn.Module):
    def __init__(self, cfg, embedding, layers, mixer, head, *, tokenwise=False):
        super().__init__()
        self.embed_tokens = embedding
        self.layers = nn.ModuleList(layers)
        self.hyper_connection_mixer = mixer
        self.lm_head = head
        self.tokenwise = tokenwise
        self.max_positions = cfg.max_position_embeddings
        self.streams = cfg.hc_count
        self.rope = cfg.rope_parameters
        self.rotary_dim = int(cfg.head_dim * self.rope.get("partial_rotary_factor", 1.0))
        self._cos = self._sin = torch.empty(0)

    def _angles(self, end):
        if len(self._cos) < end:
            capacity = min(self.max_positions, max(end, 2 * len(self._cos)))
            # The three M-RoPE axes coincide for text. Share one absolute table across layers.
            dims = torch.arange(0, self.rotary_dim, 2, dtype=torch.float32)
            inv = 1.0 / (self.rope["rope_theta"] ** (dims / self.rotary_dim))
            angles = torch.outer(torch.arange(capacity, dtype=torch.float32), inv)
            dtype = self.embed_tokens.weight.dtype
            self._cos, self._sin = (table.to(dtype).repeat(1, 2) for table in (angles.cos(), angles.sin()))
        return self._cos, self._sin

    @torch.inference_mode()
    def forward(self, token_ids: Tensor, position: int, states: Qwen4State, pages, *,
                replay=None, capture_hc=None) -> tuple[Tensor, Qwen4State]:
        """Append to reserved pages. Caller publishes returned states only on batch success."""
        if (token_ids.ndim != 1 or not len(token_ids) or token_ids.dtype not in (torch.int32, torch.int64)
                or token_ids.device.type != "cpu"):
            raise ValueError("expected a nonempty vector of CPU token IDs")
        end = position + len(token_ids)
        if (position < 0 or end > self.max_positions or len(pages) != len(self.layers)
                or len(states) != (len(self.layers) if position else 0)):
            raise ValueError("invalid Qwen4 prefix, state count or context length")
        residual = self.embed_tokens(token_ids).repeat(1, self.streams)
        cos, sin = self._angles(end)
        updated = []
        for i, layer in enumerate(self.layers):
            if replay is not None:
                replay.append(residual)
            previous = states[i] if states else None
            linear = layer.layer_type == "linear_attention"
            if position and not isinstance(previous, Qwen4GDNState if linear else QSAIndexState):
                raise ValueError(f"invalid Qwen4 continuation state at layer {i}")
            residual, state = run_layer(layer, residual, token_ids, previous, pages[i], position,
                                        cos, sin, tokenwise=self.tokenwise)
            updated.append(state)
        if capture_hc is not None:
            capture_hc.append(residual)
        if self.tokenwise and len(residual) > 1:
            hidden = torch.cat([self.hyper_connection_mixer(row)[0] for row in residual.split(1)])
        else:
            hidden, _ = self.hyper_connection_mixer(residual)
        return hidden, tuple(updated)

    @torch.inference_mode()
    def restore(self, token_ids, position, states, replay):
        """Rebuild only stateful operators. The accepted K/V rows are already in their pages."""
        end = position + len(token_ids)
        cos, sin = self._angles(end)
        restored = []
        for layer, previous, inputs in zip(self.layers, states, replay, strict=True):
            rows = inputs[:len(token_ids)]
            linear = layer.layer_type == "linear_attention"
            if linear:
                state = previous
            else:
                indexer = layer.self_attn.indexer
                state = indexer.stage(previous, position, end)
            size = 1 if self.tokenwise else len(rows)
            for part, ids in zip(rows.split(size), token_ids.split(size), strict=True):
                if linear:
                    *_, state = layer.advance(part, ids, state)
                else:
                    x, _ = layer.attn_hyper_connection(part)
                    _, tail = indexer.prepare(x, state, cos, sin, cache_only=True)
                    state.commit(tail, state.length + len(part))
            restored.append(state)
        return tuple(restored)


def load_qwen4_text(directory: Path, *, tokenwise: bool = False, native: bool = False,
                    load_mtp: bool = False) -> Qwen4Text:
    """Load a local Qwen4 checkpoint without materializing dense copies of FP8 tables."""
    if tokenwise and native:
        raise ValueError("choose one Qwen4 execution mode")
    config = json.loads((directory / "config.json").read_text())
    cfg = SimpleNamespace(**config.get("text_config", config))
    if (cfg.model_type != "qwen4_moe_text" or len(cfg.layer_types) != cfg.num_hidden_layers
            or "full_attention" not in cfg.layer_types
            or set(cfg.layer_types) - {"linear_attention", "full_attention"}
            or any(i < 1 or i > cfg.num_hidden_layers or cfg.layer_types[i - 1] != "linear_attention"
                   for i in (getattr(cfg, "ple_layer_ids", None) or []))):
        raise ValueError("expected Qwen4 GDN and QSA layers with PLE only on GDN layers")
    with torch.device("meta"):
        embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        head_type = nn.Linear if native else RowLinear
        head = head_type(cfg.hidden_size, cfg.vocab_size, bias=False)
    load_layer_weights(embedding, directory, "model.language_model.embed_tokens.", {}, 0, 1, "cpu")
    if getattr(cfg, "tie_word_embeddings", False):
        head.weight = embedding.weight
    else:
        load_layer_weights(head, directory, "lm_head.", {}, 0, 1, "cpu")
    mixer = load_qwen4_residual(directory, "output")
    if not native and not tokenwise:
        use_row_projections(mixer)
    layers = []
    for i, kind in enumerate(cfg.layer_types):
        load = load_qwen4_gdn_layer if kind == "linear_attention" else load_qwen4_qsa_layer
        layer = load(directory, i)
        layers.append(layer if native or tokenwise else stabilize_decoder(layer))
    model = Qwen4Text(cfg, embedding, layers, mixer, head, tokenwise=tokenwise)
    if load_mtp:
        from .qwen4_mtp import load_qwen4_mtp
        model.mtp = load_qwen4_mtp(directory, cfg)
    return model.eval().requires_grad_(False)
