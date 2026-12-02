"""Block drafting for the dense Qwen DFlash2 checkpoint."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .qwen_text import MLP, normalize


class DraftRMSNorm(nn.Module):
    """Qwen3 rounds the normalized row before multiplying by its learned scale."""
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        return normalize(x, self.eps).to(x.dtype) * self.weight


def rotary(x, angles):
    cos, sin = angles
    left, right = x.chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


class GroupedConv(nn.Module):
    """Learn separate two-tap input and output filters inside a proposal block."""
    def __init__(self, width, group_size):
        super().__init__()
        self.group_size = group_size
        self.base_kernel = nn.Parameter(torch.empty(2, 2, width))
        self.kernel_projection = nn.Linear(width, 4 * (width // group_size), bias=False)

    def apply_filter(self, x, delta, side):
        rows = x.unflatten(-1, (-1, self.group_size))
        base = self.base_kernel[side].unflatten(-1, (-1, self.group_size))
        out = torch.addcmul(rows * base[0], delta[:, 0, :, None], rows)
        out[1:] = torch.addcmul(out[1:] + base[1] * rows[:-1], delta[1:, 1, :, None], rows[:-1])
        return out.flatten(1)

    def forward(self, x, operation):
        delta = self.kernel_projection(x).reshape(len(x), 2, 2, -1)
        value = operation(self.apply_filter(x, delta[:, 0], 0))
        return self.apply_filter(value, delta[:, 1], 1)


class BlockAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_attention_heads * self.dim, bias=False)
        kv_width = cfg.num_key_value_heads * self.dim
        self.k_proj = nn.Linear(cfg.hidden_size, kv_width, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_width, bias=False)
        self.o_proj = nn.Linear(self.q_proj.out_features, cfg.hidden_size, bias=False)
        self.q_norm = DraftRMSNorm(self.dim, eps=cfg.rms_norm_eps)
        self.k_norm = DraftRMSNorm(self.dim, eps=cfg.rms_norm_eps)

    def project_kv(self, x, angles):
        keys = self.k_norm(self.k_proj(x).reshape(len(x), -1, self.dim))
        values = self.v_proj(x).reshape(len(x), -1, self.dim)
        return rotary(keys, angles), values

    def forward(self, x, angles, context, visible):
        queries = self.q_norm(self.q_proj(x).reshape(len(x), -1, self.dim))
        queries = rotary(queries, angles).transpose(0, 1)
        keys, values = self.project_kv(x, angles)
        keys = torch.cat((context[0], keys)).transpose(0, 1)
        values = torch.cat((context[1], values)).transpose(0, 1)
        out = F.scaled_dot_product_attention(queries.unsqueeze(0), keys.unsqueeze(0),
                                             values.unsqueeze(0), attn_mask=visible, enable_gqa=True)
        return self.o_proj(out[0].transpose(0, 1).reshape(len(x), -1))


class BlockLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = DraftRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = DraftRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = BlockAttention(cfg)
        self.mlp = MLP(cfg)
        group = cfg.dflash_config["conv_group_size"]
        self.attention_conv = GroupedConv(cfg.hidden_size, group)
        self.mlp_conv = GroupedConv(cfg.hidden_size, group)

    def forward(self, x, angles, context, visible):
        def attend(rows):
            return self.self_attn(rows, angles, context, visible)
        x = x + self.attention_conv(self.input_layernorm(x), attend)
        return x + self.mlp_conv(self.post_attention_layernorm(x), self.mlp)


class CandidateSelector(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        rank = cfg.dflash_config["selector_rank"]
        self.top_k = cfg.dflash_config["selector_top_k"]
        self.hidden_projection = nn.Linear(cfg.hidden_size, rank, bias=False)
        self.predecessor_codebook = nn.Parameter(torch.empty(cfg.vocab_size, rank))
        self.successor_codebook = nn.Parameter(torch.empty(cfg.vocab_size, rank))

    def forward(self, hidden, logits, anchor):
        unary, ids = logits.topk(min(self.top_k, logits.shape[-1]), sorted=False)
        projected = self.hidden_projection(hidden)
        successors = F.embedding(ids, self.successor_codebook)
        previous = anchor.reshape(1)
        path = []
        for row in range(len(ids)):
            pair = F.embedding(previous, self.predecessor_codebook) * projected[row]
            scores = unary[row] + (successors[row] @ pair.T).flatten()
            previous = ids[row].gather(0, scores.argmax().reshape(1))
            path.append(previous)
        return tuple(torch.cat(path).tolist())


class DFlash2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        spec = cfg.dflash_config
        if (cfg.architectures != ["DFlash2DraftModel"] or cfg.is_causal or cfg.attention_bias
                or cfg.layer_types != ["sliding_attention"] * cfg.num_hidden_layers
                or cfg.rope_parameters["rope_type"] != "default" or cfg.hidden_act != "silu"
                or spec["conv_kernel_size"] != 2 or cfg.hidden_size % spec["conv_group_size"]):
            raise ValueError("expected the non-causal sliding-window Qwen DFlash2 architecture")
        self.target_layer_ids = tuple(spec["target_layer_ids"])
        self.window = cfg.sliding_window
        self.mask_id = spec["mask_token_id"]
        self.block_size = spec["block_size"]
        self.dim = cfg.head_dim
        self.theta = cfg.rope_parameters["rope_theta"]
        if self.window < 2 or self.block_size < 2 or not 0 <= self.mask_id < cfg.vocab_size:
            raise ValueError("invalid DFlash2 window, block width or mask ID")
        self.layers = nn.ModuleList(BlockLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.fc = nn.Linear(len(self.target_layer_ids) * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.hidden_norm = DraftRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.norm = DraftRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.candidate_selector = CandidateSelector(cfg)

    def cache_budget_per_token(self):
        # A transactional update may own both the committed window and its replacement.
        return 2 * sum(proj.out_features * proj.weight.element_size()
                       for layer in self.layers for proj in (layer.self_attn.k_proj, layer.self_attn.v_proj))

    def angles(self, rows, position):
        positions = torch.arange(position, position + len(rows), device=rows.device)
        dims = torch.arange(0, self.dim, 2, device=rows.device).float()
        angle = torch.outer(positions.float(), self.theta ** (-dims / self.dim))
        return angle.cos().to(rows.dtype)[:, None], angle.sin().to(rows.dtype)[:, None]

    def extend_context(self, captured, span, position, previous):
        # Only these target rows are visible to the next anchor's sliding window.
        start = max(span.start, span.stop - self.window + 1)
        rows = [captured[i][start:span.stop] for i in self.target_layer_ids]
        fused = self.hidden_norm(self.fc(torch.cat(rows, dim=-1)))
        angles = self.angles(fused, position + start - span.start)
        keep = self.window - 1 - len(fused)
        updated = []
        for index, layer in enumerate(self.layers):
            keys, values = layer.self_attn.project_kv(fused, angles)
            if previous and keep:
                old_k, old_v = previous[index]
                keys = torch.cat((old_k[-keep:], keys))
                values = torch.cat((old_v[-keep:], values))
            updated.append((keys, values))
        return updated

    def propose(self, target, context, position, anchor, limit, vocab_size):
        ids = torch.full((limit + 1,), self.mask_id, dtype=torch.long, device=self.fc.weight.device)
        ids[0] = anchor
        x = target.embed_tokens(ids)
        angles = self.angles(x, position)
        past = len(context[0][0])
        visible = None
        if past + len(ids) > self.window:
            query = torch.arange(len(ids), device=ids.device)
            key = torch.arange(-past, len(ids), device=ids.device)
            visible = (query[:, None] - key).abs() < self.window
        for layer, memory in zip(self.layers, context):
            x = layer(x, angles, memory, visible)
        hidden = self.norm(x[1:])
        logits = target.lm_head(hidden)[:, :vocab_size]
        return self.candidate_selector(hidden, logits, ids[0])


def load_dflash2(directory: Path, target):
    cfg = SimpleNamespace(**json.loads((directory / "config.json").read_text()))
    weight = target.embed_tokens.weight
    ids = cfg.dflash_config["target_layer_ids"]
    if ((cfg.vocab_size, cfg.hidden_size) != tuple(weight.shape) or cfg.num_target_layers != len(target.layers)
            or not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(target.layers)):
        raise ValueError("DFlash2 configuration does not match target dimensions or layers")
    with torch.device("meta"):
        model = DFlash2(cfg)
    expected = model.state_dict()
    weights = {}
    with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        for name in checkpoint.keys():
            tensor = checkpoint.get_tensor(name)
            if name not in expected or tensor.shape != expected[name].shape or tensor.dtype != weight.dtype:
                raise ValueError(f"invalid DFlash2 weight: {name}")
            weights[name] = tensor.to(weight.device)
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().requires_grad_(False)
