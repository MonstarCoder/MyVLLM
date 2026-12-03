"""Load the text backbone from a local checkpoint."""
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig

from .gdn_kernel import FLAKernels
from .mtp import NativeMTP
from .qwen_text import QwenText


def load_text_model(directory: Path, *, device: str | torch.device = "cpu", load_mtp: bool = False,
                    gdn_backend: str = "torch") -> QwenText:
    if gdn_backend not in ("torch", "fla"):
        raise ValueError("gdn_backend must be torch or fla")
    if gdn_backend == "fla" and torch.device(device).type != "cuda":
        raise ValueError("FLA GDN requires a CUDA device")
    kernels = FLAKernels.load() if gdn_backend == "fla" else None
    config = AutoConfig.from_pretrained(directory, local_files_only=True)
    cfg = config.get_text_config()
    with torch.device("meta"):
        model = QwenText(cfg)
        if load_mtp:
            model.mtp = NativeMTP(cfg)
    expected = dict(model.named_parameters())
    loaded = {}
    for shard in sorted(directory.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as file:
            for name in file.keys():
                if name.startswith("model.language_model."):
                    key = name.removeprefix("model.language_model.")
                elif name == "lm_head.weight" or (load_mtp and name.startswith("mtp.")):
                    key = name
                else:
                    continue
                if key not in expected or key in loaded:
                    raise ValueError(f"unexpected or duplicate text weight: {name}")
                tensor = file.get_tensor(name)
                if tensor.shape != expected[key].shape or tensor.dtype not in (torch.bfloat16, torch.float32):
                    raise ValueError(f"invalid shape or dtype for {name}")
                loaded[key] = tensor.to(device)
    if cfg.tie_word_embeddings and "lm_head.weight" not in loaded:
        loaded["lm_head.weight"] = loaded["embed_tokens.weight"]
    model.load_state_dict(loaded, strict=True, assign=True)
    if kernels is not None:
        for layer in model.layers:
            if layer.layer_type == "linear_attention":
                if layer.linear_attn.in_proj_qkv.weight.dtype not in (torch.float16, torch.bfloat16):
                    raise ValueError("FLA GDN requires FP16 or BF16 weights")
                layer.linear_attn.fla = kernels
    return model.eval().requires_grad_(False)
