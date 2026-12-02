"""Compare the native draft's first logit row to an independent full-sequence HF decoder."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding

from myvllm.models.loader import load_text_model


def reference_hidden(model, cfg, hidden, shifted_ids):
    """Compose the checkpoint's native MTP equations with Transformers full attention."""
    weights = model.mtp.state_dict()
    def norm(x, name):
        return F.rms_norm(x.float(), (cfg.hidden_size,), 1 + weights[name].float(), cfg.rms_norm_eps).to(x.dtype)

    embedding = norm(model.embed_tokens(shifted_ids), "pre_fc_norm_embedding.weight")
    target = norm(hidden, "pre_fc_norm_hidden.weight")
    fused = F.linear(torch.cat((embedding, target), dim=-1), weights["fc.weight"])[None]
    with torch.device("meta"):
        layer = Qwen3_5DecoderLayer(cfg, layer_idx=cfg.layer_types.index("full_attention"))
    layer.load_state_dict(model.mtp.layers[0].state_dict(), assign=True)
    positions = torch.arange(len(hidden), device=hidden.device)[None]
    rotary = Qwen3_5TextRotaryEmbedding(cfg).to(hidden.device)
    mask = torch.full((len(hidden), len(hidden)), -torch.inf, dtype=hidden.dtype, device=hidden.device).triu(1)
    out = layer.eval()(fused, rotary(fused, positions), attention_mask=mask[None, None])
    return norm(out[0], "norm.weight")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    cfg = AutoConfig.from_pretrained(args.model, local_files_only=True).get_text_config()
    cfg._attn_implementation = "eager"
    model = load_text_model(args.model, load_mtp=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt = torch.tensor(tokenizer.encode("The capital of France is"))
    hidden, _ = model(prompt)
    first = model.lm_head(hidden[-1])[:len(tokenizer)].argmax().reshape(1)
    shifted = torch.cat((prompt[1:], first))
    native, _ = model.mtp.extend(hidden, model.embed_tokens(shifted), 0, None, predict=True)
    reference = reference_hidden(model, cfg, hidden, shifted)[-1:]
    actual, expected = (model.lm_head(row)[0, :len(tokenizer)].float() for row in (native, reference))
    diff = (actual - expected).abs()
    print(f"vocab={len(actual)} max_abs={diff.max().item():.6f} mean_abs={diff.mean().item():.6f} "
          f"argmax={actual.argmax().item()}/{expected.argmax().item()}")
    torch.testing.assert_close(actual, expected, atol=0.25, rtol=0.02)
    assert actual.argmax() == expected.argmax()


if __name__ == "__main__":
    main()
