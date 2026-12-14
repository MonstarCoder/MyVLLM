"""Compare a complete Qwen4 GDN decoder layer, including request state, on CPU."""
import argparse
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from myvllm.models.qwen4_decoder import load_qwen4_gdn_layer
from scripts.qwen4_decoder_reference import max_row_error, reference_decoder


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--layer", type=int, default=1)
    args = parser.parse_args()
    i = args.layer
    layer = load_qwen4_gdn_layer(args.model, i)
    cfg = Qwen4MoeTextConfig.from_pretrained(args.model, local_files_only=True)
    cfg._experts_implementation = "eager"
    tokens = torch.tensor([7, 13, 5, 19, 7, cfg.eos_token_id, 7, 13, 5, 23, 29, 31, 5, 7, 13])
    x = torch.randn(len(tokens), cfg.hc_count * cfg.hidden_size, generator=torch.Generator().manual_seed(42)).bfloat16()
    ref = reference_decoder(args.model, cfg, i, tokens)
    whole = None
    for chunks in ([len(tokens)], [1, 1, 3, 1, 2, 6, 1]):
        cache, state, start = DynamicCache(config=cfg), None, 0
        outputs = []
        row_errors, memory_errors, max_abs = [], [], 0.
        for n in chunks:
            stop = start + n
            inputs, ids = x[start:stop], tokens[start:stop]
            actual, state = layer(inputs, ids, state)
            expected = ref(inputs[None], position_embeddings=None, ple_input_ids=ids[None], cache=cache)[0]
            row_errors.append(max_row_error(actual, expected))
            max_abs = max(max_abs, (actual.float() - expected.float()).abs().max().item())
            history = cache.get_conv_state(i, state_idx=0)[0]
            tail = history.narrow(-1, history.size(1) - state.gdn.history.size(1), state.gdn.history.size(1))
            torch.testing.assert_close(state.gdn.history, tail, atol=0, rtol=0)
            memory = cache.get_recurrent_state(i)[0]
            memory_errors.append(max_row_error(state.gdn.memory, memory))
            if state.ple is not None:
                torch.testing.assert_close(state.ple.token_history, cache.get_conv_state(i, state_idx=2)[0], atol=0, rtol=0)
                torch.testing.assert_close(state.ple.conv_history, cache.get_conv_state(i, state_idx=1)[0], atol=0, rtol=0)
            outputs.append(actual)
            start = stop
        actual = torch.cat(outputs)
        whole = actual if whole is None else whole
        split_error = max_row_error(actual, whole)
        print(f"chunks={chunks} max_abs={max_abs:g} max_row_rel_l2={max(row_errors):.6g} "
              f"gdn_max_head_rel_l2={max(memory_errors):.6g} whole_vs_chunks={split_error:.6g}")
        if not all(value <= 0.02 for value in [*row_errors, split_error]):
            raise AssertionError("residual relative L2 error exceeds 2%")
        if not all(value <= 1e-5 for value in memory_errors):
            raise AssertionError("recurrent memory relative L2 error exceeds 1e-5")


if __name__ == "__main__":
    main()
