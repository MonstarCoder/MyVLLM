"""Compare a real Qwen4 MoE layer with the Transformers eager implementation."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextSparseMoeBlock

from myvllm.models.qwen4_moe import load_qwen4_moe


def fp8_reference_weights(directory, prefix, cfg):
    """Read the official index independently and dequantize into the HF packed layout."""
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize

    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    converter = Fp8Dequantize(None)
    with ExitStack() as stack:
        shards = {}
        def read(key):
            name = prefix + key
            path = directory / index[name]
            if path not in shards:
                shards[path] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            return shards[path].get_tensor(name)

        def projection(expert, proj):
            base = f"experts.{expert}.{proj}."
            return converter._dequantize_one(read(base + "weight"), read(base + "weight_scale_inv"), torch.bfloat16)

        width, hidden = cfg.moe_intermediate_size, cfg.hidden_size
        gate_up = torch.empty(cfg.num_experts, 2 * width, hidden, dtype=torch.bfloat16)
        down = torch.empty(cfg.num_experts, hidden, width, dtype=torch.bfloat16)
        for expert in range(cfg.num_experts):
            gate_up[expert, :width] = projection(expert, "gate_proj")
            gate_up[expert, width:] = projection(expert, "up_proj")
            down[expert] = projection(expert, "down_proj")
        keys = ("gate.weight", "shared_expert_gate.weight", "shared_expert.gate_proj.weight",
                "shared_expert.up_proj.weight", "shared_expert.down_proj.weight")
        return {**{key: read(key) for key in keys}, "experts.gate_up_proj": gate_up, "experts.down_proj": down}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    args = parser.parse_args()
    layer = load_qwen4_moe(args.model, args.layer)
    cfg = Qwen4MoeTextConfig.from_pretrained(args.model, local_files_only=True)
    cfg._experts_implementation = "eager"
    with torch.device("meta"):
        ref = Qwen4MoeTextSparseMoeBlock(cfg)
    weights = (fp8_reference_weights(args.model, f"model.language_model.layers.{args.layer}.mlp.", cfg)
               if layer.experts.fp8 else layer.state_dict())
    ref.load_state_dict(weights, strict=True, assign=True)
    rng = torch.Generator().manual_seed(42)
    for n in (1, 8):
        x = torch.randn(n, cfg.hidden_size, generator=rng).bfloat16()
        weights, ids = layer.route(x)
        _, expected_weights, expected_ids = ref.gate(x)
        torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
        torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)
        oracle_routed = ref.experts(x, expected_ids, expected_weights)
        actual_routed = layer.experts(x, ids, weights)
        expected = ref(x.unsqueeze(0)).squeeze(0)
        actual = layer(x)
        for observed, oracle in ((actual_routed, oracle_routed), (actual, expected)):
            torch.testing.assert_close(observed, oracle)
        print(f"tokens={n} active_experts={ids.unique().numel()} "
              f"routed_max_abs={(actual_routed - oracle_routed).abs().max().item():g} "
              f"output_max_abs={(actual - expected).abs().max().item():g}")


if __name__ == "__main__":
    main()
