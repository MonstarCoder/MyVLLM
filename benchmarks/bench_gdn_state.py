"""Compare steady-state CPU decode of the first GDN layer with and without a state pool."""
import argparse
import statistics
import time
from pathlib import Path

import torch

from myvllm.cache.gdn_pool import GDNStatePool
from myvllm.models.loader import load_text_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    model = load_text_model(args.model)
    layer = next(layer for layer in model.layers if layer.layer_type == "linear_attention")
    token = torch.tensor([760])
    hidden = layer.input_layernorm(model.embed_tokens(token))
    mixer = layer.linear_attn
    position = torch.tensor([0])  # GDN uses sequence order, independent of absolute position.
    pool = GDNStatePool(1)
    baseline = pooled = None
    timings = {"reference": [], "pooled": []}
    addresses = set()
    for step in range(35):
        order = ("reference", "pooled") if step % 2 else ("pooled", "reference")
        for name in order:
            start = time.perf_counter()
            if name == "pooled":
                with pool.reserve(0) as slot:
                    actual, pooled = mixer(hidden, position, pooled, slot[0])
                    slot[0] = pooled
            else:
                expected, baseline = mixer(hidden, position, baseline)
            elapsed = time.perf_counter() - start
            if step >= 5:
                timings[name].append(1000 * elapsed)
        addresses.add((pooled.history.data_ptr(), pooled.memory.data_ptr()))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(pooled.history, baseline.history, rtol=0, atol=0)
        torch.testing.assert_close(pooled.memory, baseline.memory, rtol=0, atol=0)
    for name, values in timings.items():
        print(f"{name} median {statistics.median(values):.3f} ms")
    print(f"pooled history/memory buffer pairs: {len(addresses)}")


if __name__ == "__main__":
    main()
