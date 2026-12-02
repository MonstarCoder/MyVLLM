"""Replay two BF16 CPU prompts and count tokens seen by QwenText.forward."""
import argparse
from pathlib import Path

import torch

from myvllm import Engine
from myvllm.models.loader import load_text_model
from myvllm.runner import TorchRunner


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    model = load_text_model(args.model)
    prompts = ((760, 6511, 314, 9338, 369), (760, 6511, 314, 9338, 314))
    reference = []
    for entries in (0, 2):
        runner = TorchRunner(model, kv_blocks=4, block_size=2, prefix_cache_entries=entries,
                             prefix_interval=4 if entries else None)
        engine = Engine(runner, token_budget=4)
        for index, prompt in enumerate(prompts):
            spans = []
            def record(module, inputs):
                spans.append((inputs[1], len(inputs[0])))
            with model.register_forward_pre_hook(record):
                engine.add_request(prompt, max_new_tokens=1)
                while engine.has_requests:
                    events = engine.step()
            token = events[0].token_id
            if entries:
                assert token == reference[index]
            else:
                reference.append(token)
            print(f"entries={entries} prompt={index} spans={spans} "
                  f"prefill_tokens={sum(n for _, n in spans)} output={token}")


if __name__ == "__main__":
    main()
