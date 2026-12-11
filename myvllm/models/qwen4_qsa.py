"""Qwen4 text-only sparse attention indexer for one contiguous request."""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .qwen_text import RMSNorm
from .tp_weights import load_layer_weights


@dataclass
class QSAIndexState:
    group_keys: Tensor
    tail: Tensor
    capacity: int
    length: int = 0


def _rotate(x, cos, sin):
    width = cos.shape[-1]
    left, right = x[..., :width].chunk(2, dim=-1)
    rotated = x[..., :width] * cos + torch.cat((-right, left), dim=-1) * sin
    return torch.cat((rotated, x[..., width:]), dim=-1)


class QSAIndexer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.group = cfg.indexer_compress_ratio
        self.budget = cfg.indexer_budget
        self.heads = cfg.indexer_n_heads
        self.dim = cfg.indexer_head_dim
        if (cfg.indexer_kv_heads != 1 or self.group < 1 or self.budget < self.group
                or self.budget % self.group):
            raise ValueError("expected one indexer KV head and a budget of whole groups")
        self.index_qk_proj = nn.Linear(cfg.hidden_size, (self.heads + 1) * self.dim, bias=False)
        self.q_layernorm = RMSNorm(self.dim, cfg.rms_norm_eps)
        self.k_layernorm = RMSNorm(self.dim, cfg.rms_norm_eps)

    def new_state(self, max_tokens: int) -> QSAIndexState:
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        weight = self.index_qk_proj.weight
        return QSAIndexState(weight.new_empty(max_tokens // self.group, self.dim, dtype=torch.float32),
                             weight.new_empty(self.group - 1, self.dim), max_tokens)

    @torch.no_grad()
    def forward(self, hidden: Tensor, state: QSAIndexState, cos: Tensor, sin: Tensor) -> Tensor:
        """Append [T,H]. RoPE tables start at position zero. Return logical IDs, padded with -1."""
        start = state.length
        end = start + len(hidden)
        if hidden.ndim != 2 or not len(hidden) or end > state.capacity:
            raise ValueError("expected a nonempty token chunk within indexer state capacity")
        if (cos.ndim != 2 or cos.shape != sin.shape or len(cos) < end or
                not 0 < cos.size(1) <= self.dim or cos.size(1) % 2):
            raise ValueError("invalid text RoPE tables")
        past_groups, old_tail = divmod(start, self.group)
        complete, remainder = divmod(end, self.group)
        # The first query that can drop a group has seen budget + group tokens.
        dense_rows = min(len(hidden), max(0, self.budget + self.group - 1 - start))
        if dense_rows == len(hidden):
            k = F.linear(hidden, self.index_qk_proj.weight[-self.dim:])
        else:
            q, k = self.index_qk_proj(hidden).split((self.heads * self.dim, self.dim), dim=-1)
        pending = torch.cat((state.tail[:old_tail], k)) if old_tail else k
        new_rows = (complete - past_groups) * self.group
        if new_rows:
            means = pending[:new_rows].reshape(-1, self.group, self.dim).float().mean(dim=1)
            starts = slice(past_groups * self.group, complete * self.group, self.group)
            state.group_keys[past_groups:complete] = _rotate(
                self.k_layernorm(means.to(k.dtype)), cos[starts], sin[starts])
        counts = torch.arange(start + 1, end + 1, device=hidden.device)[:, None]
        width = min(end, self.budget + self.group - 1)
        indices = torch.empty(len(hidden), width, device=hidden.device, dtype=torch.int32)
        if dense_rows:
            ids = torch.arange(width, device=hidden.device, dtype=torch.int32)
            indices[:dense_rows] = torch.where(ids < counts[:dense_rows], ids, -1)
        if dense_rows < len(hidden):
            query = self.q_layernorm(q[dense_rows:].reshape(-1, self.heads, self.dim))
            query = _rotate(query, cos[start + dense_rows:end, None], sin[start + dense_rows:end, None])
            scores = (query.float() @ state.group_keys[:complete].T).relu_().sum(dim=1)
            scores /= math.sqrt(self.dim)
            visible_counts = counts[dense_rows:]
            visible = visible_counts // self.group
            scores.masked_fill_(torch.arange(complete, device=hidden.device) >= visible, -torch.inf)
            # Equal scores keep the earlier logical group, regardless of chunk boundaries.
            groups = scores.argsort(dim=-1, descending=True, stable=True)[:, :self.budget // self.group]
            offsets = torch.arange(self.group, device=hidden.device)
            selected = groups[..., None] * self.group + offsets
            indices[dense_rows:, :self.budget] = selected.flatten(1)
            tail = visible * self.group + offsets[:-1]
            indices[dense_rows:, self.budget:] = tail.masked_fill(tail >= visible_counts, -1)
        if remainder:
            state.tail[:remainder].copy_(pending[new_rows:])
        state.length = end
        return indices


def load_qwen4_indexer(directory: Path, layer_index: int, *, device="cpu") -> QSAIndexer:
    config = json.loads((directory / "config.json").read_text())
    cfg = SimpleNamespace(**config.get("text_config", config))
    if (cfg.model_type != "qwen4_moe_text" or not 0 <= layer_index < len(cfg.layer_types)
            or cfg.layer_types[layer_index] != "full_attention"):
        raise ValueError("expected a Qwen4 sparse attention layer")
    with torch.device("meta"):
        indexer = QSAIndexer(cfg)
    prefix = f"model.language_model.layers.{layer_index}.self_attn.indexer."
    return load_layer_weights(indexer, directory, prefix, {}, 0, 1, device)
