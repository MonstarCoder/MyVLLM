"""Eager text-only Qwen3.8. Unpadded single-sequence and packed inference."""
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .gdn_kernel import FLAReplay
from myvllm.cache.gdn_pool import DeltaState, GDNSlot
from myvllm.cache.paged_kv import CPUPageView, CUDAPageView


@dataclass(frozen=True)
class AttentionState:
    keys: Tensor
    values: Tensor


LayerState = AttentionState | DeltaState | CPUPageView | CUDAPageView | None


def advance_memory(memory, key, value, decay, beta, dest):
    key = key[:, :, None]
    memory = torch.mul(memory, decay[:, None, None], out=dest)
    prediction = (memory * key).sum(dim=1)
    correction = (value - prediction) * beta[:, None]
    return torch.add(memory, key * correction[:, None, :], out=dest)


@dataclass
class GDNReplay:
    source: DeltaState
    dest: DeltaState
    window: Tensor
    keys: Tensor
    values: Tensor
    decay: Tensor
    beta: Tensor

    def restore(self, count: int) -> None:
        """Rebuild only the accepted recurrence steps from the committed state."""
        memory = self.source.memory
        for i in range(count):
            memory = advance_memory(memory, self.keys[i], self.values[i], self.decay[i],
                                    self.beta[i], self.dest.memory)
        width = self.dest.history.shape[1]
        self.dest.history.copy_(self.window[:, count:count + width])


@dataclass
class PackedBatch:
    positions: Tensor
    spans: list[slice]
    sources: list[tuple[LayerState, ...]]
    slots: list[GDNSlot]
    replays: list[list[GDNReplay | FLAReplay] | None] | None = None


def normalize(x: Tensor, eps: float) -> Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    def __init__(self, size, eps, *, group_size=None):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(size))
        self.eps = eps
        self.group_size = group_size

    def forward(self, x):
        if self.group_size is None:
            normed = normalize(x, self.eps)
        else:
            groups = x.unflatten(-1, (-1, self.group_size))
            normed = normalize(groups, self.eps).flatten(-2)
        return (normed * (1 + self.weight.float())).to(x.dtype)


class GatedAttention(nn.Module):
    def __init__(self, cfg, *, head_partitions=1):
        super().__init__()
        self.head_dim = cfg.head_dim
        self.groups = cfg.num_attention_heads // cfg.num_key_value_heads
        q_size = (cfg.num_attention_heads // head_partitions) * self.head_dim
        kv_size = (cfg.num_key_value_heads // head_partitions) * self.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, 2 * q_size, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, kv_size, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_size, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(q_size, cfg.hidden_size, bias=cfg.attention_bias)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        rope = cfg.rope_parameters
        if rope["rope_type"] != "default":
            raise ValueError("only default text RoPE is supported")
        self.rotary_dim = int(self.head_dim * rope.get("partial_rotary_factor", 1.0))
        self.theta = rope["rope_theta"]

    def rotate(self, x, positions):
        # All three MRoPE axes use the same position for text-only inputs.
        dims = torch.arange(0, self.rotary_dim, 2, device=x.device).float()
        angles = torch.outer(positions.float(), self.theta ** (-dims / self.rotary_dim))
        cos = angles.cos().to(x.dtype).unsqueeze(1)
        sin = angles.sin().to(x.dtype).unsqueeze(1)
        first, second = x[..., :self.rotary_dim].chunk(2, dim=-1)
        return torch.cat((first * cos - second * sin, second * cos + first * sin,
                          x[..., self.rotary_dim:]), dim=-1)

    def _project(self, x, positions):
        length = x.shape[0]
        q, gate = self.q_proj(x).reshape(length, -1, 2 * self.head_dim).chunk(2, dim=-1)
        q = self.rotate(self.q_norm(q), positions)
        k, v = self.project_kv(x, positions)
        return q, k, v, gate

    def project_kv(self, x, positions):
        k = self.k_proj(x).reshape(len(x), -1, self.head_dim)
        v = self.v_proj(x).reshape(len(x), -1, self.head_dim)
        return self.rotate(self.k_norm(k), positions), v

    def _attend(self, q, k, v, positions, state):
        if isinstance(state, (CPUPageView, CUDAPageView)):
            context = state.attend(q, k, v)
            next_state = None  # The runner owns the persistent layer buffers.
        else:
            q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
            if state is not None:
                k = torch.cat((state.keys, k), dim=1)
                v = torch.cat((state.values, v), dim=1)
            next_state = AttentionState(k, v)
            keys = k.repeat_interleave(self.groups, dim=0)
            values = v.repeat_interleave(self.groups, dim=0)
            scores = (q @ keys.transpose(-1, -2)) * self.head_dim ** -0.5
            future = torch.arange(k.shape[1], device=q.device) > positions[:, None]
            weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1, dtype=torch.float32)
            context = (weights.to(v.dtype) @ values).transpose(0, 1)
        return context, next_state

    def forward(self, x, positions, state, *, spans=None):
        q, k, v, gate = self._project(x, positions)
        if spans is None:
            context, next_state = self._attend(q, k, v, positions, state)
        else:
            contexts, next_state = [], []
            for span, source in zip(spans, state):
                part, saved = self._attend(q[span], k[span], v[span], positions[span], source)
                if isinstance(saved, AttentionState) and source is None:
                    # A cold contiguous slice otherwise keeps every peer's K/V alive.
                    saved = AttentionState(saved.keys.clone(), saved.values.clone())
                contexts.append(part)
                next_state.append(saved)
            context = torch.cat(contexts)
        return self.o_proj((context * gate.sigmoid()).flatten(1)), next_state


class DeltaNorm(nn.Module):
    def __init__(self, size, eps, gate_activation=F.silu):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.gate_activation = gate_activation
        self.eps = eps

    def forward(self, x, gate):
        scaled = normalize(x, self.eps).to(x.dtype) * self.weight
        return (scaled * self.gate_activation(gate.float())).to(x.dtype)


class GatedDeltaNet(nn.Module):
    def __init__(self, cfg, *, head_partitions=1, gate_activation=F.silu):
        super().__init__()
        self.kernels = None
        self.key_dim = cfg.linear_key_head_dim
        self.value_dim = cfg.linear_value_head_dim
        self.key_heads = cfg.linear_num_key_heads // head_partitions
        self.value_heads = cfg.linear_num_value_heads // head_partitions
        key_size = self.key_heads * self.key_dim
        value_size = self.value_heads * self.value_dim
        channels = 2 * key_size + value_size
        self.in_proj_qkv = nn.Linear(cfg.hidden_size, channels, bias=False)
        self.in_proj_z = nn.Linear(cfg.hidden_size, value_size, bias=False)
        self.in_proj_a = nn.Linear(cfg.hidden_size, self.value_heads, bias=False)
        self.in_proj_b = nn.Linear(cfg.hidden_size, self.value_heads, bias=False)
        self.conv1d = nn.Conv1d(channels, channels, cfg.linear_conv_kernel_dim,
                                groups=channels, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.value_heads))
        self.dt_bias = nn.Parameter(torch.ones(self.value_heads))
        self.norm = DeltaNorm(self.value_dim, cfg.rms_norm_eps, gate_activation)
        self.out_proj = nn.Linear(value_size, cfg.hidden_size, bias=False)

    def unit_heads(self, x):
        heads = x.reshape(-1, self.key_heads, self.key_dim).float()
        heads = heads * torch.rsqrt(heads.square().sum(dim=-1, keepdim=True) + 1e-6)
        return heads.repeat_interleave(self.value_heads // self.key_heads, dim=1)

    def _recur(self, raw, gate, beta, state, output, replay=None):
        length = raw.shape[1]
        width = self.conv1d.kernel_size[0] - 1
        history = raw.new_zeros(raw.shape[0], width) if state is None else state.history
        window = torch.cat((history, raw), dim=-1)
        mixed = F.silu(self.conv1d(window)).T
        key_size = self.key_heads * self.key_dim
        q, k, v = mixed.split((key_size, key_size, self.value_heads * self.value_dim), dim=-1)
        tail = window[:, length:]
        if self.kernels is not None:
            q = q.reshape(length, self.key_heads, self.key_dim)
            k = k.reshape_as(q)
            v = v.reshape(length, self.value_heads, self.value_dim)
            rows, memory = self.kernels.run(q, k, v, gate, beta, state)
            if output is not None and output.history.dtype == tail.dtype:
                history = output.history.copy_(tail)
            else:
                history = tail.contiguous()
            next_state = DeltaState(history, memory)
            if replay is not None:
                replay.append(FLAReplay(self.kernels, state, next_state, window, q, k, v, gate, beta))
            return rows, next_state

        decay = gate
        q = self.unit_heads(q) * self.key_dim ** -0.5
        k = self.unit_heads(k)
        v = v.reshape(length, self.value_heads, self.value_dim).float()
        dest = output.memory if output is not None else None
        if state is None:
            memory = dest.zero_() if dest is not None else v.new_zeros(
                self.value_heads, self.key_dim, self.value_dim)
        else:
            memory = state.memory
        if dest is None and length > 1 and torch.is_inference_mode_enabled():
            # A cold chunk needs only one writable recurrence buffer. The
            # incoming request memory remains committed until the batch succeeds.
            dest = memory if state is None else torch.empty_like(memory)
        outputs = []
        for i in range(length):
            memory = advance_memory(memory, k[i], v[i], decay[i], beta[i], dest)
            outputs.append((memory * q[i, :, :, None]).sum(dim=1))
        if output is not None and output.history.dtype == tail.dtype:
            output.history.copy_(tail)
            next_state = output
        else:
            next_state = DeltaState(tail.contiguous(), memory)
        if replay is not None:
            replay.append(GDNReplay(state, next_state, window, k, v, decay, beta))
        return outputs, next_state

    def forward(self, x, positions, state, output=None, *, spans=None, replays=None):
        raw = self.in_proj_qkv(x).T
        gate = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias.float())
        if self.kernels is None:
            gate = gate.exp()
        beta = self.in_proj_b(x).sigmoid().float()
        if spans is None:
            mixed, next_state = self._recur(raw, gate, beta, state, output,
                                            replays[0] if replays is not None else None)
            if self.kernels is None:
                mixed = torch.stack(mixed)
        else:
            mixed, next_state = [], []
            for row, (span, source, dest) in enumerate(zip(spans, state, output)):
                part, saved = self._recur(raw[:, span], gate[span], beta[span], source, dest,
                                          replays[row] if replays is not None else None)
                if self.kernels is None:
                    mixed.extend(part)
                else:
                    mixed.append(part)
                next_state.append(saved)
            mixed = torch.stack(mixed) if self.kernels is None else torch.cat(mixed)
        gate = self.in_proj_z(x).reshape(len(x), self.value_heads, self.value_dim)
        out = self.norm(mixed.to(x.dtype), gate)
        return self.out_proj(out.flatten(1)), next_state


class MLP(nn.Module):
    def __init__(self, cfg, *, intermediate_size=None):
        super().__init__()
        width = cfg.intermediate_size if intermediate_size is None else intermediate_size
        self.up_proj = nn.Linear(cfg.hidden_size, width, bias=False)
        self.gate_proj = nn.Linear(cfg.hidden_size, width, bias=False)
        self.down_proj = nn.Linear(width, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg, layer_type, *, tp_group=None):
        super().__init__()
        self.layer_type = layer_type
        if tp_group is not None:
            from .tp_attention import TensorParallelAttention
            from .tp_gdn import TensorParallelGDN
            from .tp_mlp import TensorParallelMLP
        if layer_type == "full_attention":
            self.self_attn = GatedAttention(cfg) if tp_group is None else TensorParallelAttention(cfg, tp_group)
        elif layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(cfg) if tp_group is None else TensorParallelGDN(cfg, tp_group)
        else:
            raise ValueError(f"unsupported layer type: {layer_type}")
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg) if tp_group is None else TensorParallelMLP(cfg, tp_group)

    def feed_forward(self, residual):
        return residual + self.mlp(self.post_attention_layernorm(residual))

    def forward(self, x, positions, state, output=None, *, spans=None, replays=None, decode_graph=None):
        normed = self.input_layernorm(x)
        if self.layer_type == "full_attention":
            update, new_state = self.self_attn(normed, positions, state, spans=spans)
        else:
            update, new_state = self.linear_attn(normed, positions, state, output, spans=spans, replays=replays)
        if decode_graph is not None:
            return decode_graph.finish(self, x, update), new_state
        return self.feed_forward(x + update), new_state


class QwenText(nn.Module):
    def __init__(self, cfg, *, tp_group=None):
        super().__init__()
        if cfg.model_type != "qwen3_5_text" or cfg.hidden_act != "silu":
            raise ValueError("expected a dense Qwen3.8-compatible text configuration")
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.tp_group = tp_group
        self.layers = nn.ModuleList(DecoderLayer(cfg, kind, tp_group=tp_group) for kind in cfg.layer_types)
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, tokens: Tensor, position: int = 0,
                states: tuple[LayerState, ...] = (), *,
                gdn_slot: GDNSlot | None = None, packed: PackedBatch | None = None, replays=None, captured=None, decode_graph=None):
        """Return hidden rows and updated state for the input sequence or packed requests."""
        if packed is not None:
            return self._forward_packed(tokens, packed, captured, decode_graph)
        x = self.embed_tokens(tokens)
        positions = torch.arange(position, position + len(tokens), device=x.device)
        next_states = []
        for index, layer in enumerate(self.layers):
            output = gdn_slot[index] if gdn_slot is not None else None
            x, state = layer(x, positions, states[index] if states else None, output, replays=replays,
                             decode_graph=decode_graph)
            if gdn_slot is not None and layer.layer_type == "linear_attention":
                gdn_slot[index] = state
            if captured is not None and index in captured:
                captured[index] = x
            next_states.append(state)
        return self.norm(x), tuple(next_states)

    def _forward_packed(self, tokens: Tensor, packed: PackedBatch, captured=None, decode_graph=None):
        """Project all token rows together. Recurrent and attention reads stay inside each span."""
        x = self.embed_tokens(tokens)
        next_states = [[] for _ in packed.spans]
        for index, layer in enumerate(self.layers):
            sources = [state[index] if state else None for state in packed.sources]
            outputs = [slot[index] for slot in packed.slots] if layer.layer_type == "linear_attention" else None
            x, saved = layer(x, packed.positions, sources, outputs, spans=packed.spans, replays=packed.replays,
                             decode_graph=decode_graph)
            if captured is not None and index in captured:
                captured[index] = x
            for row, state in enumerate(saved):
                if outputs is not None:
                    packed.slots[row][index] = state
                next_states[row].append(state)
        return self.norm(x), [tuple(state) for state in next_states]
