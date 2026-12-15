"""Replay Qwen4 greedy, n-gram and native MTP with cold and warm prefix caches."""
import argparse
from pathlib import Path

from myvllm.checkpoint import TextCheckpoint, checkpoint_eos_ids
from myvllm.engine import Engine
from myvllm.engine.scheduler import Phase
from myvllm.models.qwen4_text import load_qwen4_text
from myvllm.qwen4_runner import Qwen4Runner


class MeasuredRunner(Qwen4Runner):
    def execute(self, batch):
        results = super().execute(batch)
        for item in batch:
            if item.phase == Phase.PREFILL:
                self.prefill += len(item.token_ids)
            else:
                self.steps += 1
                if item.draft_limit or item.verifies_draft:
                    self.proposed += item.draft_limit or len(item.token_ids) - 1
                    self.extra += len(results[item.request_id]) - 1
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--prompt", default="1, 2, 3, 4, 5, 6,")
    parser.add_argument("--max-new-tokens", type=int, default=7)
    args = parser.parse_args()
    tokenizer = TextCheckpoint(args.model).tokenizer()
    ids = tokenizer.encode(args.prompt)
    eos = checkpoint_eos_ids(args.model, tokenizer)
    model = load_qwen4_text(args.model, load_mtp=True)
    blocks = (len(ids) + args.max_new_tokens + 2) // 4
    expected = None
    for method, window in (("ngram", 0), ("ngram", 3), ("mtp", 3)):
        runner = MeasuredRunner(model, kv_blocks=blocks, block_size=4, prefix_cache_entries=4,
                                tokenizer_vocab_size=len(tokenizer))
        engine = Engine(runner, token_budget=16, draft_method=method, draft_tokens=window, eos_ids=eos)
        for warm in (False, True):
            runner.prefill = runner.steps = runner.proposed = runner.extra = 0
            engine.add_request(ids, max_new_tokens=args.max_new_tokens)
            output = []
            while engine.has_requests:
                output.extend(event.token_id for event in engine.step())
            print(f"method={method if window else 'greedy'} warm={warm} prefill={runner.prefill} "
                  f"steps={runner.steps} proposed={runner.proposed} extra={runner.extra} ids={output}", flush=True)
            if expected is None:
                expected = output
            if output != expected:
                raise AssertionError("draft or prefix reuse changed greedy output")
            skip = (len(ids) - 1) // 4 * 4 if warm else 0
            if runner.prefill != len(ids) - skip:
                raise AssertionError("unexpected prefix match")


if __name__ == "__main__":
    main()
