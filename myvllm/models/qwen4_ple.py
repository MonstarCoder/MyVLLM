"""Single-request Qwen4 text PLE with checkpoint-native sharded n-gram tables."""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

from .qwen_text import RMSNorm
from .tp_weights import layer_weight_files, load_layer_weights


@dataclass(frozen=True)
class PLEState:
    token_history: Tensor
    conv_history: Tensor


class NGramTable(nn.Module):
    def __init__(self, cfg, tensors, fp8):
        super().__init__()
        self.eos = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
        self.order = cfg.ngram_size
        self.heads = cfg.heads_per_ngram
        head_count = (self.order - 1) * self.heads
        if self.order < 2 or self.heads < 1 or cfg.ple_embed_dim % head_count:
            raise ValueError("invalid n-gram head layout")
        self.row_width = cfg.ple_embed_dim // head_count
        for name, count in (("layer_multipliers", self.order), ("ngram_heads_vocab_sizes", head_count),
                            ("ngram_heads_offsets", head_count)):
            buf = tensors[name]
            if buf.shape != (count,) or buf.dtype != torch.int64:
                raise ValueError(f"invalid {name}")
            self.register_buffer(name, buf)
        sizes = self.ngram_heads_vocab_sizes
        if (sizes <= 0).any() or not torch.equal(self.ngram_heads_offsets, sizes.cumsum(0) - sizes):
            raise ValueError("invalid head vocabulary ranges")
        if fp8:
            scale = tensors["ngram_embedding.weight_scale"]
            if scale.shape != (1,) or scale.dtype != torch.bfloat16 or not (scale.isfinite() & (scale > 0)).all():
                raise ValueError("invalid n-gram FP8 weight_scale")
            self.register_buffer("weight_scale", scale)
        self.fp8 = fp8
        ends = []
        total = 0
        for i in range(cfg.split_ngram_parts):
            weight = tensors[f"ngram_embedding.shard_{i}.weight"]
            if (weight.ndim != 2 or weight.size(1) != self.row_width or not weight.size(0)
                    or weight.dtype != (torch.float8_e4m3fn if fp8 else torch.bfloat16)):
                raise ValueError(f"invalid n-gram shard {i}")
            self.register_buffer(f"shard_{i}", weight)
            total += weight.size(0)
            ends.append(total)
        divisor = cfg.make_ngram_vocab_size_divisible_by
        if divisor <= 0 or total != ((int(sizes.sum()) + divisor - 1) // divisor) * divisor:
            raise ValueError("n-gram table capacity disagrees with vocabulary sizes")
        self.register_buffer("boundaries", torch.tensor(ends[:-1], dtype=torch.long), persistent=False)
        self.starts = (0, *ends[:-1])

    def row_ids(self, tokens: Tensor, previous: Tensor):
        history = torch.cat((previous, tokens))
        mixed = tokens * self.layer_multipliers[0]
        blocked = torch.zeros_like(tokens, dtype=torch.bool)
        parts = []
        for lag in range(1, self.order):
            earlier = history.narrow(0, self.order - 1 - lag, len(tokens))
            shifted = torch.where(blocked, self.eos, earlier) if lag > 1 else earlier
            mixed = mixed ^ (shifted * self.layer_multipliers[lag])
            heads = slice((lag - 1) * self.heads, lag * self.heads)
            parts.append(mixed[:, None] % self.ngram_heads_vocab_sizes[heads] + self.ngram_heads_offsets[heads])
            if lag + 1 < self.order:
                blocked |= earlier == self.eos
        return torch.cat(parts, dim=-1), history[-(self.order - 1):].clone()

    def forward(self, ids):
        flat = ids.flatten()
        shards, order = torch.bucketize(flat, self.boundaries, right=True).sort()
        active, counts = torch.unique_consecutive(shards, return_counts=True)
        output = torch.empty(flat.numel(), self.row_width, dtype=torch.bfloat16, device=flat.device)
        for shard, positions in zip(active.tolist(), order.split(counts.tolist())):
            weight = getattr(self, f"shard_{shard}")
            local = flat[positions] - self.starts[shard]
            # CPU index_select copies whole rows and supports E4M3 storage.
            rows = weight.index_select(0, local)
            if self.fp8:
                rows = rows.to(torch.bfloat16) * self.weight_scale
            output.index_copy_(0, positions, rows)
        return output.reshape(len(ids), -1)


class Qwen4PLE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.hidden = cfg.hidden_size
        self.streams = cfg.hc_count
        packed = self.hidden * self.streams
        self.key_proj = nn.Linear(cfg.ple_embed_dim, packed, bias=False)
        self.value_proj = nn.Linear(cfg.ple_embed_dim, self.hidden, bias=False)
        self.norm_key = RMSNorm(packed, cfg.rms_norm_eps, group_size=self.hidden)
        self.norm_query = RMSNorm(packed, cfg.rms_norm_eps, group_size=self.hidden)
        self.norm_conv = RMSNorm(packed, cfg.rms_norm_eps, group_size=self.hidden)
        self.conv1d = nn.Conv1d(packed, packed, cfg.ple_conv_kernel_size, groups=packed,
                                dilation=cfg.ngram_size, bias=False)
        self.history_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size

    @torch.no_grad()
    def forward(self, residual: Tensor, tokens: Tensor, state: PLEState | None = None):
        if (tokens.ndim != 1 or tokens.dtype not in (torch.int32, torch.int64) or not len(tokens)
                or residual.shape != (len(tokens), self.hidden * self.streams)):
            raise ValueError("expected one packed residual row per input token ID")
        tokens = tokens.long()
        table = self.ple_embedding
        previous = tokens.new_full((table.order - 1,), table.eos) if state is None else state.token_history
        ids, token_history = table.row_ids(tokens, previous)
        embeddings = table(ids)
        key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.streams, self.hidden))
        query = self.norm_query(residual).reshape_as(key)
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(self.hidden)
        gate = (gate.abs().clamp_min(1e-6).sqrt() * gate.sign()).sigmoid()
        values = (gate * self.value_proj(embeddings).unsqueeze(1)).flatten(1)
        current = self.norm_conv(values).T
        window = (F.pad(current, (self.history_len, 0)) if state is None
                  else torch.cat((state.conv_history, current), dim=-1))
        conv = F.silu(self.conv1d(window.unsqueeze(0))).squeeze(0).T
        history = window.narrow(-1, len(tokens), self.history_len).clone()
        return residual + (values + conv), PLEState(token_history, history)


def load_qwen4_ple(directory: Path, layer_index: int = 1) -> Qwen4PLE:
    """Load the CPU reference from local BF16 or FP8 text weights. Layer index is zero-based."""
    config = json.loads((directory / "config.json").read_text())
    cfg = SimpleNamespace(**config.get("text_config", config))
    if cfg.model_type != "qwen4_moe_text" or layer_index + 1 not in cfg.ple_layer_ids:
        raise ValueError("expected a Qwen4 text layer with PLE")
    quant = config.get("quantization_config") or {}
    if quant and quant.get("quant_method") != "fp8":
        raise ValueError("expected BF16 or FP8 PLE weights")
    prefix = f"model.language_model.layers.{layer_index}.ple."
    with torch.device("meta"):
        layer = Qwen4PLE(cfg)
    load_layer_weights(layer, directory, prefix, {}, 0, 1, "cpu")
    if layer.key_proj.weight.dtype != torch.bfloat16:
        raise ValueError("expected BF16 PLE projections, normalization and convolution weights")
    prefix += "ple_embedding."
    names = ["layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"]
    names.extend(f"ngram_embedding.shard_{i}.weight" for i in range(cfg.split_ngram_parts))
    if quant:
        names.append("ngram_embedding.weight_scale")
    shards = layer_weight_files(directory, {prefix + name for name in names})
    tensors = {}
    for shard, keys in shards.items():
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in keys.intersection(handle.keys()):
                name = key.removeprefix(prefix)
                if name in tensors:
                    raise ValueError(f"duplicate PLE weight: {key}")
                tensors[name] = handle.get_tensor(key)
    if missing := set(names).difference(tensors):
        raise ValueError(f"missing PLE weights: {sorted(missing)}")
    layer.ple_embedding = NGramTable(cfg, tensors, bool(quant))
    return layer.eval()
