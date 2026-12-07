import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from tests.integration.tiny_model import TinyModelTestCase


def check_rank(rank, directory, init_file, use_cuda):
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    from safetensors.torch import load_file
    from myvllm.models.tp_mlp import load_mlp_layer

    device = torch.device("cuda", rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if use_cuda else "gloo", rank=rank, world_size=2,
                            init_method=Path(init_file).as_uri(), timeout=timedelta(seconds=60))
    try:
        path = Path(directory)
        layer = load_mlp_layer(path, 1, group=dist.group.WORLD, device=device)
        # Compare to full tensors independently of the TP loader, including rank 1 offsets.
        weights = {}
        for shard in path.glob("*.safetensors"):
            weights.update(load_file(shard))
        prefix = "model.language_model.layers.1.mlp."
        cols = slice(rank * 24, (rank + 1) * 24)
        for name, param in layer.named_parameters():
            if not param.is_contiguous() or param.untyped_storage().nbytes() != param.numel() * param.element_size():
                raise AssertionError(f"rank {rank}: {name} must own compact shard storage")
            full = weights[prefix + name]
            expected = full[:, cols] if name == "down_proj.weight" else full[cols, :]
            torch.testing.assert_close(param.cpu(), expected, rtol=0, atol=0)
        x = torch.linspace(-1, 1, 96, device=device).reshape(3, 32)
        def project(name, inputs):
            return torch.nn.functional.linear(inputs, weights[prefix + name + ".weight"].to(device))
        expected = project("down_proj", torch.nn.functional.silu(project("gate_proj", x)) * project("up_proj", x))
        with torch.inference_mode(), patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
            actual = layer(x)
            reduce.assert_called_once()
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
    finally:
        dist.destroy_process_group()


class TensorParallelMLPTest(TinyModelTestCase):
    def save_layer(self, path):
        from safetensors.torch import save_file
        cfg = self.ref.config.get_text_config()
        cfg.save_pretrained(path)
        mapping = {}
        for i, (name, tensor) in enumerate(self.model.layers[1].mlp.state_dict().items()):
            key = "model.language_model.layers.1.mlp." + name
            mapping[key] = f"split-{i}.safetensors"
            save_file({key: tensor}, path / mapping[key])
        return mapping

    def compare_two_processes(self, use_cuda):
        import torch.distributed as dist
        import torch.multiprocessing as mp
        if not use_cuda and not dist.is_gloo_available():
            self.skipTest("requires Gloo")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            mapping = self.save_layer(path)
            (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
            mp.spawn(check_rank, args=(directory, str(path / "rendezvous"), use_cuda), nprocs=2, join=True)

    def test_gloo_indexed_checkpoint(self):
        self.compare_two_processes(False)

    def test_nccl_indexed_checkpoint(self):
        import torch
        if torch.cuda.device_count() < 2 or not torch.distributed.is_nccl_available():
            self.skipTest("requires two CUDA devices and NCCL")
        self.compare_two_processes(True)

    def test_unindexed_dense_and_incomplete_layer(self):
        import torch
        from myvllm.models.tp_mlp import load_mlp_layer
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            mapping = self.save_layer(path)
            dense = load_mlp_layer(path, 1)
            for name, tensor in dense.state_dict().items():
                torch.testing.assert_close(tensor, self.model.layers[1].mlp.state_dict()[name], rtol=0, atol=0)
            (path / next(iter(mapping.values()))).unlink()
            with self.assertRaisesRegex(RuntimeError, "Missing key"):
                load_mlp_layer(path, 1)
            with self.assertRaisesRegex(ValueError, "layer index"):
                load_mlp_layer(path, 2)
