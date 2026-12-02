"""Compare one draft block against z-lab/dflash using the same target features."""
import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from myvllm.models.dflash2 import load_dflash2
from myvllm.models.loader import load_text_model


@torch.inference_mode()
def main():
    from dflash.model import DFlash2DraftModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("--prompt", default="The capital of France is")
    args = parser.parse_args()
    target = load_text_model(args.target)
    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    tokens = tokenizer(args.prompt, return_tensors="pt").input_ids[0]
    draft = load_dflash2(args.draft, target)
    captured = dict.fromkeys(draft.target_layer_ids)
    hidden, _ = target(tokens, captured=captured)
    anchor = target.lm_head(hidden[-1])[:len(tokenizer)].argmax()
    context = draft.extend_context(captured, slice(0, len(tokens)), 0, None)
    block = torch.full((1, draft.block_size), draft.mask_id)
    block[0, 0] = anchor
    ours = {}
    def observe(module, inputs):
        ours["logits"] = inputs[1]
    handle = draft.candidate_selector.register_forward_pre_hook(observe)
    try:
        path = draft.propose(target, context, len(tokens), anchor, draft.block_size - 1, len(tokenizer))
    finally:
        handle.remove()
    reference = DFlash2DraftModel.from_pretrained(args.draft, dtype=target.embed_tokens.weight.dtype,
                                                  local_files_only=True).eval()
    combined = torch.cat([captured[i] for i in draft.target_layer_ids], dim=-1)
    positions = torch.arange(len(tokens) + draft.block_size).unsqueeze(0)
    rows = reference(position_ids=positions, noise_embedding=target.embed_tokens(block),
                     target_hidden=combined.unsqueeze(0))[:, 1:]
    logits = reference.compute_logits(rows, target.lm_head)[..., :len(tokenizer)]
    ref_path, _, _ = reference.candidate_selector.select(rows, logits, anchor.reshape(1), 0)
    ref_path = tuple(ref_path[0].tolist())
    delta = (ours["logits"].float() - logits[0].float()).abs()
    print(f"draft={path} reference={ref_path} max_abs={delta.max():.6f} mean_abs={delta.mean():.6f}")
    torch.testing.assert_close(ours["logits"], logits[0], atol=0.125, rtol=0.005)
    if path != ref_path:
        raise AssertionError("draft paths differ")


if __name__ == "__main__":
    main()
