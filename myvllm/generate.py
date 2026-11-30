"""Offline text completion with the eager CPU backend."""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from .cpu_runner import CPURunner, load_text_model
from .engine import Engine
from .sampling_params import SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local Qwen3.8-27B checkpoint directory")
    parser.add_argument("prompt", help="raw text completion prompt")
    parser.add_argument("--max-new-tokens", type=int, default=2)
    parser.add_argument("--token-budget", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 uses greedy decoding")
    parser.add_argument("--top-k", type=int, default=0, help="maximum candidates (0 or -1 disables)")
    parser.add_argument("--top-p", type=float, default=1.0, help="nucleus probability threshold")
    parser.add_argument("--seed", type=int, help="request-local sampling seed")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.token_budget < 1:
        parser.error("--max-new-tokens and --token-budget must be positive")
    try:
        sampling_params = SamplingParams(temperature=args.temperature, top_k=args.top_k,
                                         top_p=args.top_p, seed=args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokens = tokenizer.encode(args.prompt)
    if not tokens:
        parser.error("prompt must encode to at least one token")
    config_path = args.model / "generation_config.json"
    settings = json.loads(config_path.read_text()) if config_path.exists() else {}
    eos = settings.get("eos_token_id", tokenizer.eos_token_id)
    eos_ids = [eos] if isinstance(eos, int) else eos or []
    runner = CPURunner(load_text_model(args.model), tokenizer_vocab_size=len(tokenizer))
    engine = Engine(runner, token_budget=args.token_budget, eos_ids=eos_ids)
    engine.add_request(tokens, max_new_tokens=args.max_new_tokens, sampling_params=sampling_params)
    output = []
    while engine.has_requests:
        output.extend(event.token_id for event in engine.step())
    print(tokenizer.decode(output, skip_special_tokens=True))


if __name__ == "__main__":
    main()
