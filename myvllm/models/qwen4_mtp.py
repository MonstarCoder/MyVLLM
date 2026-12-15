"""Qwen4 native MTP. The draft consumes the packed, pre-mixer residual stream."""
import torch
from torch import nn

from .qwen4_decoder import Qwen4QSADecoderLayer
from .qwen4_linear import RowLinear
from .qwen4_moe import load_qwen4_moe
from .qwen4_qsa import Qwen4SparseAttention
from .qwen4_residual import Qwen4GatedResidual
from .qwen4_text import stabilize_decoder, use_row_projections
from .qwen_text import RMSNorm
from .tp_weights import load_layer_weights


class Qwen4MTP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width, streams = cfg.hidden_size, cfg.hc_count
        self.pre_fc_norm_embedding = RMSNorm(width, cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(width * streams, cfg.rms_norm_eps)
        self.fc_embedding = RowLinear(width, width, bias=False)
        self.fc_hidden = RowLinear(width, width, bias=False)

        def mixer(output=False):
            return Qwen4GatedResidual(width, streams, cfg.hc_lowrank, cfg.rms_norm_eps, output_mixer=output)

        self.hyper_connection_mixer = mixer(True)
        # Load the FP8 expert buffers separately from the BF16 parameters.
        self.layers = nn.ModuleList([Qwen4QSADecoderLayer(Qwen4SparseAttention(cfg), mixer(), None, mixer())])

    def fuse(self, residual, embedding):
        token = self.fc_embedding(self.pre_fc_norm_embedding(embedding))
        streams = self.pre_fc_norm_hidden(residual).reshape(-1, token.size(-1))
        hidden = self.fc_hidden(streams).view(len(token), -1, token.size(-1))
        return (hidden + token[:, None]).flatten(1)

    def extend(self, residual, embedding, position, previous, pages, angles, *, predict):
        """Replace speculative pages with target-conditioned pairs. Only the last row can draft."""
        x = self.fuse(residual, embedding)
        layer = self.layers[0]
        state = layer.self_attn.indexer.stage(previous, position, position + len(x))
        prefix = len(x) - int(predict)
        if prefix:
            hidden, _ = layer.attn_hyper_connection(x[:prefix])
            _, tail = layer.self_attn.prepare(hidden, state, pages.span(0, prefix), *angles, cache_only=True)
            state.commit(tail, position + prefix)
        last = layer(x[-1:], state, pages.span(prefix, 1), *angles) if predict else None
        return last, state

    def propose(self, model, previous, pages, position, limit, vocab_size, angles):
        residual, committed = previous
        layer = self.layers[0]
        # The first candidate comes directly from the previous residual.
        if limit > 1:
            state = layer.self_attn.indexer.stage(committed, position, position + limit - 1)
        drafts = []
        for i in range(limit):
            hidden, _ = self.hyper_connection_mixer(residual)
            token = model.lm_head(hidden)[:, :vocab_size].argmax(-1)
            drafts.append(token.item())
            if i + 1 < limit:
                x = self.fuse(residual, model.embed_tokens(token))
                residual = layer(x, state, pages.span(i, 1), *angles)
        return tuple(drafts)


def load_qwen4_mtp(directory, cfg):
    spec = getattr(cfg, "mtp", None) or {}
    count = getattr(cfg, "mtp_num_hidden_layers", spec.get("num_hidden_layers"))
    if (count != 1 or spec.get("num_hidden_layers", count) != 1
            or getattr(cfg, "mtp_use_dedicated_embeddings", False)
            or spec.get("layer_types", ["full_attention"]) != ["full_attention"]
            or spec.get("mtp_use_hidden_state_from_layer") is not None
            or spec.get("rope_theta", cfg.rope_parameters["rope_theta"]) != cfg.rope_parameters["rope_theta"]):
        raise ValueError("Qwen4 MTP requires one QSA layer, final residual and shared embeddings and RoPE")
    with torch.device("meta"):
        mtp = Qwen4MTP(cfg)
    load_layer_weights(mtp, directory, "mtp.", {}, 0, 1, "cpu")
    mtp.layers[0].mlp = load_qwen4_moe(directory, 0, mtp=True)
    stabilize_decoder(mtp.layers[0])
    use_row_projections(mtp.hyper_connection_mixer)
    return mtp.eval().requires_grad_(False)
