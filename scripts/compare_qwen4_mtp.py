"""Check native Qwen4 MTP with independent fusion and a Transformers eager QSA decoder."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from myvllm.cache.paged_kv import PagedKVCache
from myvllm.models.qwen4_mtp import load_qwen4_mtp
from scripts.compare_qwen4_moe import fp8_reference_weights
from scripts.qwen4_decoder_reference import max_row_error


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    path = parser.parse_args().model
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]

    def read(name):
        with safe_open(path / index[name], framework="pt", device="cpu") as shard:
            return shard.get_tensor(name)

    cfg = Qwen4MoeTextConfig.from_pretrained(path, local_files_only=True)
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    cfg.ple_layer_ids = []
    cfg.num_hidden_layers = 1
    cfg.layer_types = ["indexed_attention"]
    with torch.device("meta"):
        ref = hf.Qwen4MoeTextDecoderLayer(cfg, 0)
        mixer = hf.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
        norm_h = hf.Qwen4MoeTextRMSNorm(cfg.hidden_size * cfg.hc_count, eps=cfg.rms_norm_eps)
        norm_e = hf.Qwen4MoeTextRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    for name, module in ref.named_children():
        prefix = "mtp.layers.0." + name + "."
        weights = (fp8_reference_weights(path, prefix, cfg) if name == "mlp"
                   else {k: read(prefix + k) for k in module.state_dict()})
        module.load_state_dict(weights, assign=True)
    for name, module in (("hyper_connection_mixer", mixer), ("pre_fc_norm_hidden", norm_h),
                         ("pre_fc_norm_embedding", norm_e)):
        module.load_state_dict({k: read(f"mtp.{name}.{k}") for k in module.state_dict()}, assign=True)
    fc_e, fc_h = read("mtp.fc_embedding.weight"), read("mtp.fc_hidden.weight")
    embedding = read("model.language_model.embed_tokens.weight")
    head = read("lm_head.weight")
    mtp = load_qwen4_mtp(path, SimpleNamespace(**json.loads((path / "config.json").read_text())["text_config"]))
    model = SimpleNamespace(layers=mtp.layers, embed_tokens=torch.nn.Embedding.from_pretrained(embedding),
                            lm_head=lambda x: F.linear(x, head))
    pool = PagedKVCache(model, num_blocks=4, block_size=2)
    ids = torch.tensor([7, 13, 5, 19, 7])
    rows = torch.randn(len(ids), cfg.hidden_size * cfg.hc_count, generator=torch.Generator().manual_seed(13)).bfloat16()
    cos, sin = hf.Qwen4MoeTextRotaryEmbedding(cfg)(rows, torch.arange(7)[None])
    cache = DynamicCache(config=cfg)
    state = None
    start = 0
    reference_ids = []
    for end in (2, 5, 6, 7):
        for j in range(start, end):
            residual = rows[j:j+1] if j < len(ids) else expected
            token = ids[j:j+1] if j < len(ids) else target.argmax(-1)
            shared = F.linear(norm_e(embedding[token]), fc_e)
            fused = torch.cat([F.linear(stream, fc_h) + shared
                               for stream in norm_h(residual).split(cfg.hidden_size, dim=-1)], dim=-1)
            expected = ref(fused[None], (cos[:, j:j+1], sin[:, j:j+1]),
                           attention_mask=torch.arange(j + 2)[None], cache=cache)[0]
        target = F.linear(mixer(expected), head)
        with pool.reserve(0, start, end - start, ()) as pages:
            x = rows[start:end] if start < len(ids) else actual
            tokens = ids[start:end] if start < len(ids) else logits.argmax(-1)
            actual, state = mtp.extend(x, embedding[tokens], start, state, pages[0], (cos[0], sin[0]), predict=True)
            logits = F.linear(mtp.hyper_connection_mixer(actual)[0], head)
        print(f"position={end-1} residual={max_row_error(actual, expected):g} "
              f"logits={max_row_error(logits, target):g} top1={logits.argmax().item()}", flush=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(logits, target, rtol=0, atol=0)
        if end == len(ids):
            previous = actual, state
        if end >= len(ids):
            reference_ids.append(target.argmax().item())
        start = end

    # Rewind the two feedback rows. Exercise the production proposal loop
    # from the original prefix, independently of the target verifier.
    pool.trim(0, len(ids))
    with pool.reserve(0, len(ids), len(reference_ids), ()) as pages:
        drafts = mtp.propose(model, previous, pages[0], len(ids), len(reference_ids), len(head), (cos[0], sin[0]))
    if drafts != tuple(reference_ids):
        raise AssertionError(f"MTP proposed {drafts}, expected {reference_ids}")
    print(f"proposals={drafts}")


if __name__ == "__main__":
    main()
