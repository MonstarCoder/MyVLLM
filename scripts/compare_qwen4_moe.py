"""Compare a real Qwen4 BF16 MoE layer with the Transformers eager implementation."""
import argparse
from pathlib import Path

import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextSparseMoeBlock

from myvllm.models.qwen4_moe import load_qwen4_moe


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
    ref.load_state_dict(layer.state_dict(), strict=True, assign=True)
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
