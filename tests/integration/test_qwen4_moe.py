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
                    config = {"text_config": cfg}
                    if not normalize:
                        config["quantization_config"] = {}
                    config_path.write_text(json.dumps(config))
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
            with self.assertRaisesRegex(ValueError, "128 x 128"):
                load_qwen4_moe(path, 1)

    def test_fp8_block_order_edges_and_storage(self):
        import torch
        from torch.nn import functional as F
        from safetensors.torch import save_file
        from myvllm.models.qwen4_moe import load_qwen4_moe

        hidden, width = 259, 131
        cfg = dict(model_type="qwen4_moe_text", num_hidden_layers=1, hidden_act="silu",
                   num_experts=1, num_experts_per_tok=1, hidden_size=hidden,
                   moe_intermediate_size=width, shared_expert_intermediate_size=4)
        quant = dict(quant_method="fp8", activation_scheme="dynamic", weight_block_size=[128, 128])
        prefix = "model.language_model.layers.0.mlp."
        raw, scales, dense = {}, {}, {}
        rng = torch.Generator().manual_seed(9)
        for proj, (n, k) in {"gate_proj": (width, hidden), "up_proj": (width, hidden),
                             "down_proj": (hidden, width)}.items():
            key = prefix + "experts.0." + proj
            weight = torch.randn(n, k, generator=rng).to(torch.float8_e4m3fn)
            grid = torch.rand((n + 127) // 128, (k + 127) // 128, generator=rng) / 8
            raw[key + ".weight"] = weight
            scales[key + ".weight_scale_inv"] = grid
            dense[proj] = (weight.float() * grid[torch.arange(n)[:, None] // 128,
                                                 torch.arange(k)[None, :] // 128]).bfloat16()
        for key, shape in {"gate.weight": (1, hidden), "shared_expert_gate.weight": (1, hidden),
                           "shared_expert.gate_proj.weight": (4, hidden),
                           "shared_expert.up_proj.weight": (4, hidden),
                           "shared_expert.down_proj.weight": (hidden, 4)}.items():
            raw[prefix + key] = torch.zeros(shape, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text(json.dumps({"text_config": cfg, "quantization_config": quant}))
            mapping = {}
            for filename, tensors in (("weights.safetensors", raw), ("scales.safetensors", scales)):
                save_file(tensors, path / filename)
                mapping.update(dict.fromkeys(tensors, filename))
            (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
            layer = load_qwen4_moe(path, 0)
            x = torch.randn(2, hidden, generator=rng).bfloat16()
            gate = F.linear(x, dense["gate_proj"])
            up = F.linear(x, dense["up_proj"])
            expected = F.linear(F.silu(gate) * up, dense["down_proj"])
            torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
            for key, tensor in layer.state_dict().items():
                original = (scales if key.endswith("scale_inv") else raw)[prefix + key]
                self.assertEqual(tensor.dtype, original.dtype)
                self.assertTrue(torch.equal(tensor.view(torch.uint8), original.view(torch.uint8)))

            key = prefix + "experts.0.down_proj.weight_scale_inv"
            for bad_scale in (scales[key].T.contiguous(), scales[key].bfloat16()):
                save_file({**scales, key: bad_scale}, path / "scales.safetensors")
                with self.assertRaisesRegex(ValueError, "down_proj.weight_scale_inv"):
                    load_qwen4_moe(path, 0)
            del mapping[key]
            (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
            with self.assertRaisesRegex(ValueError, "weight index missing"):
                load_qwen4_moe(path, 0)

    def test_expert_rows_follow_slot_then_token_order(self):
        import torch
        from types import SimpleNamespace
        from unittest.mock import patch
        from myvllm.models.qwen4_moe import RoutedExperts

        experts = RoutedExperts(SimpleNamespace(num_experts=3, hidden_size=1, moe_intermediate_size=2))
        x = torch.tensor([[1.], [2.], [3.], [4.]])
        ids = torch.tensor([[1, 0], [0, 2], [2, 0], [0, 1]])
        scores = torch.tensor([[.3, .7], [.4, .6], [.6, .4], [.2, .8]])
        seen = {}

        def project(expert, tokens):
            seen[expert] = tokens.flatten().tolist()
            return tokens * (expert + 1)

        with patch.object(experts, "project", project):
            actual = experts(x, ids, scores)
        self.assertEqual(seen[0], [2., 4., 1., 3.])
        torch.testing.assert_close(actual, x * ((ids + 1) * scores).sum(-1, keepdim=True))
