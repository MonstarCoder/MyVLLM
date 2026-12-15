"""Load the text backbone from a local checkpoint."""
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from transformers import AutoConfig

from .gdn_kernel import FLAKernels
from .mtp import NativeMTP
from .qwen_text import QwenText
from .tp_gdn import TensorParallelGDN, packed_gdn_rows
from .tp_weights import read_tp_weight


def load_text_model(directory: Path, *, device: str | torch.device = "cpu", load_mtp: bool = False,
                    gdn_backend: str = "torch", tp_group=None) -> QwenText:
    if gdn_backend not in ("torch", "fla"):
        raise ValueError("gdn_backend must be torch or fla")
    if gdn_backend == "fla" and torch.device(device).type != "cuda":
        raise ValueError("FLA GDN requires a CUDA device")
    kernels = FLAKernels.load() if gdn_backend == "fla" else None
    config = AutoConfig.from_pretrained(directory, local_files_only=True)
    cfg = config.get_text_config()
    device = torch.device(device)
    if tp_group is not None:
        if load_mtp:
            raise ValueError("TP with Native MTP is not supported")
        if (not getattr(cfg, "attn_output_gate", True) or min(cfg.num_key_value_heads, cfg.linear_num_key_heads) < 1
                or cfg.num_attention_heads % cfg.num_key_value_heads or cfg.linear_num_value_heads % cfg.linear_num_key_heads):
            raise ValueError("TP requires gated attention and whole head groups")
    with torch.device("meta"):
        model = QwenText(cfg, tp_group=tp_group)
        if load_mtp:
            model.mtp = NativeMTP(cfg)
    expected = dict(model.named_parameters())
    shard_specs = {}
    if tp_group is not None:
        rank, size = dist.get_rank(tp_group), dist.get_world_size(tp_group)
        for prefix, module in model.named_modules():
            packed = packed_gdn_rows(module) if isinstance(module, TensorParallelGDN) else {}
            for param, axis in getattr(module, "shard_axes", {}).items():
                shard_specs[f"{prefix}.{param}"] = axis, packed.get(param)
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
                if key in shard_specs:
                    axis, packed = shard_specs[key]
                    loaded[key] = read_tp_weight(name, file.get_slice(name), expected[key].shape,
                                                 axis, packed, rank, size, device)
                    continue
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
                layer.linear_attn.kernels = kernels
    return model.eval().requires_grad_(False)
