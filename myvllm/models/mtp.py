"""Qwen's single native multi-token prediction layer, with shared embedding and head."""
import torch
from torch import nn

from myvllm.cache.paged_kv import CPUPageView, CUDAPageView
from .qwen_text import AttentionState, DecoderLayer, RMSNorm


def page_span(state, offset, length):
    if isinstance(state, (CPUPageView, CUDAPageView)):
        return state.span(offset, length)
    return state


class NativeMTP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if getattr(cfg, "mtp_num_hidden_layers", 0) != 1 or getattr(cfg, "mtp_use_dedicated_embeddings", False):
            raise ValueError("expected one native MTP layer with shared embeddings")
        self.pre_fc_norm_embedding = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.fc = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.layers = nn.ModuleList([DecoderLayer(cfg, "full_attention")])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def extend(self, hidden, embedding, position, state, *, predict):
        """Cache confirmed shifted pairs; only the last row may need a draft hidden."""
        x = self.fc(torch.cat((self.pre_fc_norm_embedding(embedding),
                               self.pre_fc_norm_hidden(hidden)), dim=-1))
        layer = self.layers[0]
        prefix = len(x) - int(predict)
        positions = torch.arange(position, position + len(x), device=x.device)
        if prefix:
            normed = layer.input_layernorm(x[:prefix])
            keys, values = layer.self_attn.project_kv(normed, positions[:prefix])
            if isinstance(state, (CPUPageView, CUDAPageView)):
                page_span(state, 0, prefix).store(keys, values)
            else:
                keys, values = keys.transpose(0, 1), values.transpose(0, 1)
                if state is not None:
                    keys = torch.cat((state.keys, keys), dim=1)
                    values = torch.cat((state.values, values), dim=1)
                state = AttentionState(keys, values)
        if predict:
            output, cache = layer(x[-1:], positions[-1:], page_span(state, prefix, 1))
            return self.norm(output), cache
        return None, state if isinstance(state, AttentionState) else None

    def propose(self, model, hidden, state, position, limit, vocab_size):
        """Use private uncommitted tail slots; target-conditioned rows replace them after verification."""
        tokens = []
        for offset in range(limit):
            logits = model.lm_head(hidden)[:, :vocab_size]
            token = logits.argmax(dim=-1)
            tokens.append(token)
            if offset + 1 < limit:
                view = page_span(state, offset, 1)
                hidden, cache = self.extend(hidden, model.embed_tokens(token), position + offset, view, predict=True)
                if not isinstance(state, (CPUPageView, CUDAPageView)):
                    state = cache
        return tuple(torch.cat(tokens).tolist())
