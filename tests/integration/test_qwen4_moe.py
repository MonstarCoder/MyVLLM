import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "safetensors")),
                     "install the model extra")
class Qwen4MoETest(unittest.TestCase):
    def test_routing_and_shared_expert_from_checkpoint(self):
        import torch
        from torch.nn import functional as F
        from safetensors.torch import save_file
        from myvllm.models.qwen4_moe import load_qwen4_moe

        cfg = dict(model_type="qwen4_moe_text", num_hidden_layers=2, hidden_act="silu",
                   num_experts=4, num_experts_per_tok=2, hidden_size=2, moe_intermediate_size=3,
                   shared_expert_intermediate_size=5)
        rng = torch.Generator().manual_seed(7)
        weights = {name: torch.randn(shape, generator=rng) for name, shape in {
            "experts.gate_up_proj": (4, 6, 2), "experts.down_proj": (4, 2, 3),
            "shared_expert.gate_proj.weight": (5, 2), "shared_expert.up_proj.weight": (5, 2),
            "shared_expert.down_proj.weight": (2, 5), "shared_expert_gate.weight": (1, 2)}.items()}
        weights["gate.weight"] = torch.tensor([[3., 0.], [2., 2.], [0., 3.], [-9., -9.]])
        weights["experts.down_proj"][3].fill_(float("nan"))
        x = torch.eye(2)
        ids = torch.tensor([[0, 1], [2, 1]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            prefix = "model.language_model.layers.1.mlp."
            save_file({prefix + k: v for k, v in weights.items()}, path / "layer.safetensors")
            config_path = path / "config.json"
            for normalize in (True, False):
                with self.subTest(normalize=normalize):
                    if not normalize:
                        cfg["norm_topk_prob"] = False
                    config_path.write_text(json.dumps({"text_config": cfg}))
                    layer = load_qwen4_moe(path, 1)
                    probs = weights["gate.weight"].T.softmax(-1).gather(1, ids)
                    if normalize:
                        probs /= probs.sum(-1, keepdim=True)
                    scores, actual_ids = layer.route(x)
                    torch.testing.assert_close(actual_ids, ids)
                    torch.testing.assert_close(scores, probs)
                    expected = []
                    for row, token in enumerate(x):
                        gate = weights["shared_expert.gate_proj.weight"] @ token
                        up = weights["shared_expert.up_proj.weight"] @ token
                        shared = weights["shared_expert.down_proj.weight"] @ (F.silu(gate) * up)
                        out = shared * (weights["shared_expert_gate.weight"] @ token).sigmoid()
                        for slot, expert in enumerate(ids[row]):
                            gate, up = (weights["experts.gate_up_proj"][expert] @ token).chunk(2)
                            routed = weights["experts.down_proj"][expert] @ (F.silu(gate) * up)
                            out = out + routed * probs[row, slot]
                        expected.append(out)
                    expected = torch.stack(expected)
                    torch.testing.assert_close(layer(x.unsqueeze(0)), expected.unsqueeze(0))
                    torch.testing.assert_close(layer(x[:1]), expected[:1])
            config_path.write_text(json.dumps({"text_config": cfg, "quantization_config": {"quant_method": "fp8"}}))
            with self.assertRaisesRegex(ValueError, "unquantized"):
                load_qwen4_moe(path, 1)
