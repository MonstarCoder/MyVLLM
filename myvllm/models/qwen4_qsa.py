"""Qwen4 text-only sparse attention indexer for one contiguous request."""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from myvllm.cache.paged_kv import CPUPageView

from .qwen_text import GatedAttention, RMSNorm
from .tp_weights import load_layer_weights


@dataclass
class QSAIndexState:
    group_keys: Tensor
    tail: Tensor
    capacity: int
    length: int = 0

    def commit(self, tail, end):
        if len(tail):
            self.tail[:len(tail)].copy_(tail)
        self.length = end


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
        self.stable = False
        self.k_layernorm = RMSNorm(self.dim, cfg.rms_norm_eps)

    def new_state(self, max_tokens: int) -> QSAIndexState:
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        weight = self.index_qk_proj.weight
        return QSAIndexState(weight.new_empty(max_tokens // self.group, self.dim, dtype=torch.float32),
                             weight.new_empty(self.group - 1, self.dim), max_tokens)

    def stage(self, previous: QSAIndexState | None, start: int, end: int) -> QSAIndexState:
        """Share append-only group storage, but isolate mutable tail and length until success."""
        if previous is None:
            if start:
                raise ValueError("missing QSA prefix")
            return self.new_state(end)
        if start != previous.length:
            raise ValueError("QSA prefix length mismatch")
        if end <= previous.capacity:
            return QSAIndexState(previous.group_keys, previous.tail.clone(), previous.capacity, start)
        state = self.new_state(max(end, previous.capacity * 2))
        groups, tail = divmod(start, self.group)
        state.group_keys[:groups].copy_(previous.group_keys[:groups])
        state.tail[:tail].copy_(previous.tail[:tail])
        state.length = start
        return state

    @torch.no_grad()
    def forward(self, hidden: Tensor, state: QSAIndexState, cos: Tensor, sin: Tensor) -> Tensor:
        """Append [T,H]. RoPE tables start at position zero. Return logical IDs, padded with -1."""
        indices, tail = self.prepare(hidden, state, cos, sin)
        state.commit(tail, state.length + len(hidden))
        return indices

    def prepare(self, hidden, state, cos, sin, *, sparse_only=False, cache_only=False):
        """Stage new group keys past the committed prefix. The caller commits the tail on success."""
        start = state.length
        end = start + len(hidden)
        if hidden.ndim != 2 or not len(hidden) or end > state.capacity:
            raise ValueError("expected a nonempty token chunk within indexer state capacity")
        if (cos.ndim != 2 or cos.shape != sin.shape or len(cos) < end or
                not 0 < cos.size(1) <= self.dim or cos.size(1) % 2):
            raise ValueError("invalid text RoPE tables")
        past_groups, old_tail = divmod(start, self.group)
        complete = end // self.group
        # The first query that can drop a group has seen budget + group tokens.
        dense_rows = min(len(hidden), max(0, self.budget + self.group - 1 - start))
        # Keep the output width identical on both sides of the first sparse
        # query. A narrower BF16 projection may round the keys differently.
        if not self.stable and dense_rows == len(hidden):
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
        if cache_only:
            return None, pending[new_rows:]
        width = min(end, self.budget + self.group - 1)
        first = dense_rows if sparse_only else 0
        indices = torch.empty(len(hidden) - first, width, device=hidden.device, dtype=torch.int32)
        if not sparse_only or dense_rows < len(hidden):
            counts = torch.arange(start + 1, end + 1, device=hidden.device)[:, None]
        if dense_rows and not sparse_only:
            ids = torch.arange(width, device=hidden.device, dtype=torch.int32)
            indices[:dense_rows] = torch.where(ids < counts[:dense_rows], ids, -1)
        if dense_rows < len(hidden):
            query = self.q_layernorm(q[dense_rows:].reshape(-1, self.heads, self.dim))
            query = _rotate(query, cos[start + dense_rows:end, None], sin[start + dense_rows:end, None])
            visible_counts = counts[dense_rows:]
            visible = visible_counts // self.group
            if self.stable and len(query) > 1:
                # Future groups cannot participate in the dot products, even
                # as masked columns that change the matrix kernel's shape.
                scores = state.group_keys.new_full((len(query), complete), -torch.inf)
                for i, row in enumerate(query.split(1)):
                    width_i = (start + dense_rows + i + 1) // self.group
                    scores[i:i+1, :width_i] = self._scores(row, state.group_keys[:width_i])
            else:
                scores = self._scores(query, state.group_keys[:complete])
                scores.masked_fill_(torch.arange(complete, device=hidden.device) >= visible, -torch.inf)
            # Equal scores keep the earlier logical group, regardless of chunk boundaries.
            groups = scores.argsort(dim=-1, descending=True, stable=True)[:, :self.budget // self.group]
            offsets = torch.arange(self.group, device=hidden.device)
            selected = groups[..., None] * self.group + offsets
            indices[dense_rows - first:, :self.budget] = selected.flatten(1)
            tail = visible * self.group + offsets[:-1]
            indices[dense_rows - first:, self.budget:] = tail.masked_fill(tail >= visible_counts, -1)
        return indices, pending[new_rows:]

    def _scores(self, query, keys):
        scores = (query.float() @ keys.T).relu_().sum(dim=1)
        return scores.div_(math.sqrt(self.dim))


def _load_qsa(directory, layer_index, cls, suffix, device):
    config = json.loads((directory / "config.json").read_text())
    cfg = SimpleNamespace(**config.get("text_config", config))
    if (cfg.model_type != "qwen4_moe_text" or not 0 <= layer_index < len(cfg.layer_types)
            or cfg.layer_types[layer_index] != "full_attention"):
        raise ValueError("expected a Qwen4 sparse attention layer")
    with torch.device("meta"):
        layer = cls(cfg)
    prefix = f"model.language_model.layers.{layer_index}.self_attn.{suffix}"
    return load_layer_weights(layer, directory, prefix, {}, 0, 1, device)


def load_qwen4_indexer(directory: Path, layer_index: int, *, device="cpu") -> QSAIndexer:
    return _load_qsa(directory, layer_index, QSAIndexer, "indexer.", device)


class Qwen4SparseAttention(GatedAttention):
    """Single-request reference over the same CPU page views used by the runner."""
    def __init__(self, cfg):
        super().__init__(cfg)
        self.indexer = QSAIndexer(cfg)

    @torch.no_grad()
    def forward(self, hidden, state: QSAIndexState, pages: CPUPageView, cos, sin):
        output, tail = self.prepare(hidden, state, pages, cos, sin)
        state.commit(tail, state.length + len(hidden))
        return output

    def prepare(self, hidden, state: QSAIndexState, pages: CPUPageView, cos, sin, *, cache_only=False):
        """Write reserved KV and stage index entries. Caller commits after its final sublayer."""
        length = len(hidden)
        start = state.length
        if (hidden.device.type != "cpu" or not isinstance(pages, CPUPageView)
                or sum(n for _, n in pages.prefix) != start
                or sum(n for _, n in pages.writes) != length):
            raise ValueError("QSA requires a CPU page reservation matching the indexer prefix and append")
        if cos.ndim != 2 or cos.size(-1) != self.rotary_dim:
            raise ValueError("QSA RoPE width must match the checkpoint")
        indices, tail = self.indexer.prepare(hidden, state, cos, sin, sparse_only=True, cache_only=cache_only)
        angles = (cos[start:start + length, None], sin[start:start + length, None])
        key = _rotate(self.k_norm(self.k_proj(hidden).reshape(length, -1, self.head_dim)), *angles)
        value = self.v_proj(hidden).reshape_as(key)
        pages.store(key, value)
        if cache_only:
            return None, tail
        query, gate = self.q_proj(hidden).reshape(length, -1, 2 * self.head_dim).chunk(2, dim=-1)
        query = _rotate(self.q_norm(query), *angles)
        if self.indexer.stable and length > 1:
            dense = length - len(indices)
            rows = []
            for i, row in enumerate(query.split(1)):
                view = pages.span(i, 1)
                selected = None if i < dense else indices[i-dense:i-dense+1]
                if start + i + 1 <= 2 * self.indexer.budget:
                    rows.append(_attend_dense(row, view, selected))
                else:
                    rows.append(_attend_selected(row, selected, view))
            context = torch.cat(rows)
        elif start + length <= 2 * self.indexer.budget:
            # While at least half the history can be selected, keep logical column
            # order for BF16 reductions and mask out the excluded groups.
            context = _attend_dense(query, pages, indices)
        else:
            dense = length - len(indices)
            context = _attend_selected(query[dense:], indices, pages)
            if dense:
                prefix = _attend_dense(query[:dense], pages.span(0, dense))
                context = torch.cat((prefix, context))
        return self.o_proj((context * gate.sigmoid()).flatten(1)), tail


# Limit a single FP32 softmax result to 320 MiB on the CPU reference path.
_MAX_SCORE_ELEMENTS = 80 * 1024**2


def _attend_dense(query, pages, indices=None):
    """Round scores and probabilities separately, as in eager BF16 attention."""
    runs = pages.prefix + pages.writes
    if len(runs) == 2 and runs[0][0] + runs[0][1] == runs[1][0]:
        # The usual decode extends the same physical run. Read it as a view.
        runs = ((runs[0][0], runs[0][1] + runs[1][1]),)

    def logical(buffer):
        parts = [buffer.narrow(0, slot, count) for slot, count in runs]
        return (parts[0] if len(parts) == 1 else torch.cat(parts)).to(query.dtype).transpose(0, 1)

    keys, values = logical(pages.keys), logical(pages.values)
    length, heads, dim = query.shape
    kv_heads, total, _ = keys.shape
    # Keep eager's per-head matrix dimensions through cached decode.
    if heads != kv_heads:
        keys = keys.repeat_interleave(heads // kv_heads, dim=0)
        values = values.repeat_interleave(heads // kv_heads, dim=0)
    positions = torch.arange(total, device=query.device)
    query_positions = positions[-length:]
    dense = length if indices is None else length - len(indices)
    result = torch.empty_like(query)
    # Preserve the full query dimension near the selection boundary. Tiling
    # it can change BF16 matmul rounding and consequently later MoE routes.
    tile = max(1, _MAX_SCORE_ELEMENTS // (heads * total))
    for begin in range(0, length, tile):
        rows = slice(begin, begin + tile)
        chunk = query[rows]
        q = chunk.transpose(0, 1)
        scores = (q @ keys.mT) * (dim ** -0.5)
        future = positions > query_positions[rows, None]
        end = begin + len(chunk)
        if end > dense:
            first = max(begin, dense)
            selected = indices[first - dense:end - dense]
            excluded = future[first - begin:]
            excluded.fill_(True)
            row, col = (selected >= 0).nonzero(as_tuple=True)
            excluded[row, selected[row, col].long()] = False
        scores.masked_fill_(future, -torch.inf)
        weights = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
        result[rows] = (weights @ values).transpose(0, 1)
    return result


def _attend_selected(query, indices, pages):
    # Each logical run maps to consecutive physical slots. Build only one offset per run.
    runs = pages.prefix + pages.writes
    logical = 0
    ends, offsets = [], []
    for slot, count in runs:
        offsets.append(slot - logical)
        logical += count
        ends.append(logical)
    boundaries = indices.new_tensor(ends[:-1], dtype=torch.long)
    deltas = indices.new_tensor(offsets, dtype=torch.long)
    kv_heads = pages.keys.size(1)
    output = torch.empty_like(query)
    # Bound temporary selected K/V to eight query rows, independently of chunk length.
    for begin in range(0, len(query), 8):
        rows = slice(begin, begin + 8)
        ids = indices[rows]
        valid = ids >= 0
        safe = torch.where(valid, ids, ids[:, :1]).long()
        slots = safe + deltas[torch.bucketize(safe, boundaries, right=True)]
        q = query[rows].unflatten(1, (kv_heads, -1))
        keys = pages.keys[slots].to(q.dtype)
        scores = torch.einsum("rhgd,rshd->rhgs", q, keys) * (q.size(-1) ** -0.5)
        scores.masked_fill_(~valid[:, None, None], -torch.inf)
        weights = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
        values = pages.values[slots].to(q.dtype)
        output[rows] = torch.einsum("rhgs,rshd->rhgd", weights, values).flatten(1, 2)
    return output


def load_qwen4_attention(directory: Path, layer_index: int, *, device="cpu") -> Qwen4SparseAttention:
    if torch.device(device).type != "cpu":
        raise ValueError("QSA paged attention currently requires CPU page views")
    return _load_qsa(directory, layer_index, Qwen4SparseAttention, "", device)
