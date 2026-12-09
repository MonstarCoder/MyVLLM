import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "safetensors")),
                     "install the model extra")
class Qwen4ResidualTest(unittest.TestCase):
    def test_checkpoint_mix_and_injection(self):
        import torch
        import torch.nn.functional as F
        from safetensors.torch import save_file
        from myvllm.models.qwen4_residual import load_qwen4_residual

        rng = torch.Generator().manual_seed(17)
        cfg = dict(model_type="qwen4_moe_text", hidden_size=3, hc_count=4, hc_lowrank=2,
                   num_hidden_layers=2, rms_norm_eps=1e-6)
        batch = torch.randn(5, 4, 3, generator=rng)
        batch *= torch.tensor([0.01, 1, 10, 100]).view(1, 4, 1)
        shards = [{}, {}]
        mapping = {}
        stages = {}
        for stage, prefix in (("attn", "layers.1.attn_hyper_connection"),
                              ("mlp", "layers.1.mlp_hyper_connection"),
                              ("output", "hyper_connection_mixer")):
            shapes = {"hc_norm.weight": (12,), "input_mix_weight_down.weight": (2, 12),
                      "input_mix_weight_up.weight": (12, 2)}
            if stage != "output":
                shapes["block_inject_weight.weight"] = (4, 12)
            weights = {key: torch.randn(shape, generator=rng) for key, shape in shapes.items()}
            stages[stage] = weights
            for i, (key, tensor) in enumerate(weights.items()):
                name = f"model.language_model.{prefix}.{key}"
                mapping[name] = f"{i % 2}.safetensors"
                shards[i % 2][name] = tensor
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text(json.dumps({"text_config": cfg}))
            (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
            for i, shard in enumerate(shards):
                save_file(shard, path / f"{i}.safetensors")
            for stage, weights in stages.items():
                with self.subTest(stage=stage):
                    mixer = load_qwen4_residual(path, stage, layer_index=None if stage == "output" else 1)
                    mixed, gates = mixer(batch.flatten(-2))
                    norm = batch / (batch.square().mean(-1, keepdim=True) + cfg["rms_norm_eps"]).sqrt()
                    norm = norm.flatten(-2) * (1 + weights["hc_norm.weight"])
                    low = F.silu(norm @ weights["input_mix_weight_down.weight"].T / 4)
                    read = torch.sigmoid(low @ weights["input_mix_weight_up.weight"].T)
                    torch.testing.assert_close(mixed, (norm * read).reshape(5, 4, 3).mean(1))
                    if stage == "output":
                        self.assertIsNone(gates)
                    else:
                        update = torch.randn(5, 3, generator=rng)
                        write = 2 * torch.sigmoid(norm @ weights["block_inject_weight.weight"].T / 4)
                        torch.testing.assert_close(gates, write)
                        expected = torch.stack([batch[:, i] + update * write[:, i:i+1] for i in range(4)], 1)
                        torch.testing.assert_close(mixer.inject(batch.flatten(-2), update, gates), expected.flatten(-2))
            with self.assertRaises(ValueError):
                load_qwen4_residual(path, "attn", layer_index=2)
