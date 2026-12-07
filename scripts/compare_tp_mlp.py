"""Compare one Qwen MLP under torchrun with two Gloo or NCCL ranks."""
import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist

from myvllm.models.tp_mlp import load_mlp_layer


@torch.inference_mode()
def compare(directory, layer_index, device):
    rank = dist.get_rank()
    layer = load_mlp_layer(directory, layer_index, group=dist.group.WORLD, device=device)
    dense = load_mlp_layer(directory, layer_index, device=device) if rank == 0 else None
    weight = layer.up_proj.weight
    generator = torch.Generator().manual_seed(42)
    for rows in (1, 8):
        shape = (rows, layer.up_proj.in_features)
        x = torch.randn(shape, generator=generator).to(weight) if rank == 0 else weight.new_empty(shape)
        dist.broadcast(x, src=0)
        actual = layer(x)
        reference = dense(x) if dense is not None else torch.empty_like(actual)
        dist.broadcast(reference, src=0)
        error = (actual.float() - reference.float()).abs()
        if rank == 0:
            print(f"backend={dist.get_backend()} layer={layer_index} rows={rows} dtype={weight.dtype} "
                  f"local_params={sum(p.numel() for p in layer.parameters())} "
                  f"max_abs={error.max().item():.8g} mean_abs={error.mean().item():.8g} "
                  f"reference_at_max={reference.flatten()[error.argmax()].item():.8g}", flush=True)
        atol, rtol = (0.008, 0.02) if weight.dtype == torch.bfloat16 else (1e-5, 1e-4)
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", 0)) != 2:
        parser.error("launch with torchrun --standalone --nproc-per-node=2")
    device = torch.device(args.device)
    if device.type == "cuda":
        local_rank = int(os.environ["LOCAL_RANK"])
        if torch.cuda.device_count() <= local_rank or not dist.is_nccl_available():
            parser.error("two visible CUDA devices and NCCL are required")
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        compare(args.model, args.layer, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
