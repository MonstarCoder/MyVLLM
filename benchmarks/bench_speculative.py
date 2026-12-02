"""Replay the same repeated-text completion with ordinary and speculative greedy decode."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

from transformers import AutoTokenizer

from myvllm import Engine, Phase
from myvllm.models.loader import load_text_model
from myvllm.runner import TorchRunner


class CountingRunner(TorchRunner):
    def execute(self, batch):
        result = super().execute(batch)
        item, = batch
        if item.phase is Phase.DECODE:
            self.decode_calls += 1
            self.proposed += item.draft_limit + len(item.token_ids) - 1
            if item.verifies_draft or item.draft_limit:
                self.accepted += len(result[item.request_id]) - 1
        return result


def replay(model, vocab, prompt, draft, lookup_min=None, lookup_max=None, method="ngram", drafter=None):
    runner = CountingRunner(model, tokenizer_vocab_size=vocab, max_cache_tokens=len(prompt) + 9, dflash2=drafter)
    runner.decode_calls = runner.proposed = runner.accepted = 0
    engine = Engine(runner, token_budget=32, draft_tokens=draft, draft_method=method,
                    prompt_lookup_min=lookup_min, prompt_lookup_max=lookup_max)
    engine.add_request(prompt, max_new_tokens=10)
    tokens = []
    while not tokens:
        tokens.extend(event.token_id for event in engine.step())
    start = perf_counter()
    while engine.has_requests:
        tokens.extend(event.token_id for event in engine.step())
    return tokens, runner.decode_calls, runner.proposed, runner.accepted, perf_counter() - start


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--method", choices=("ngram", "mtp", "dflash2"), default="ngram")
    parser.add_argument("--draft-model", type=Path, help="local DFlash2 checkpoint")
    parser.add_argument("--prompt", default="red blue red blue red blue red blue red blue")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--prompt-lookup-min", type=int)
    parser.add_argument("--prompt-lookup-max", type=int)
    args = parser.parse_args()
    if (args.method == "dflash2") != (args.draft_model is not None):
        parser.error("--method dflash2 requires --draft-model")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt = tokenizer.encode(args.prompt)
    model = load_text_model(args.model, device=args.device, load_mtp=args.method == "mtp")
    drafter = None
    if args.draft_model is not None:
        from myvllm.models.dflash2 import load_dflash2
        drafter = load_dflash2(args.draft_model, model)
    width = drafter.block_size - 1 if drafter is not None else 3
    reference = None
    samples = {0: [], width: []}
    for run in range(4):
        for draft in ((0, width) if run % 2 == 0 else (width, 0)):
            tokens, calls, proposed, accepted, elapsed = replay(
                model, len(tokenizer), prompt, draft, args.prompt_lookup_min, args.prompt_lookup_max, args.method, drafter)
            if reference is None:
                reference = tokens
            assert tokens == reference, (tokens, reference)
            if (draft and args.prompt == parser.get_default("prompt") and args.prompt_lookup_min is None
                    and args.prompt_lookup_max is None and not proposed):
                raise AssertionError("default configuration produced no draft verification on the repeated prompt")
            if run:
                samples[draft].append(elapsed)
            print(f"run={run} draft={draft} calls={calls} accepted={accepted}/{proposed} s={elapsed:.3f}", flush=True)
    print(f"tokens={reference} medians_s={[round(median(v), 3) for v in samples.values()]}")
