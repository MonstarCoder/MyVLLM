"""Compare Qwen4's two layer residual mixers and final readout with Transformers."""
import argparse
from pathlib import Path

import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

from myvllm.models.qwen4_residual import load_qwen4_residual


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    args = parser.parse_args()
    cfg = Qwen4MoeTextConfig.from_pretrained(args.model, local_files_only=True)
    rng = torch.Generator().manual_seed(42)
    # Supply identical synthetic sublayer outputs to isolate residual arithmetic.
    streams = torch.randn(3, cfg.hidden_size * cfg.hc_count, generator=rng).bfloat16()
    reference_streams = streams
    for stage in ("attn", "mlp", "output"):
        final = stage == "output"
        mixer = load_qwen4_residual(args.model, stage, layer_index=None if final else args.layer)
        ref = Qwen4MoeTextGatedResidual(cfg, use_combine=not final).eval()
        ref.load_state_dict(mixer.state_dict(), assign=True)
        mixed, gates = mixer(streams)
        expected = ref(reference_streams)
        if final:
            error = (mixed.float() - expected.float()).abs().max().item()
            torch.testing.assert_close(mixed, expected, atol=0, rtol=0)
            print(f"{stage} read_max_abs={error:g}")
            continue
        read, residual, write = expected
        update = torch.randn(3, cfg.hidden_size, generator=rng).bfloat16()
        streams = mixer.inject(streams, update, gates)
        reference_streams = residual + (update.unsqueeze(-2) * write.unsqueeze(-1)).flatten(-2)
        for actual, target in ((mixed, read), (gates, write), (streams, reference_streams)):
            torch.testing.assert_close(actual, target, atol=0, rtol=0)
        print(f"{stage} read_max_abs=0 gate_max_abs=0 residual_max_abs=0")


if __name__ == "__main__":
    main()
