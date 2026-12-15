"""Local checkpoint selection shared by completion, chat and HTTP entry points."""
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer

from .models.loader import load_text_model
from .runner import TorchRunner


def checkpoint_eos_ids(directory, tokenizer):
    config_path = directory / "generation_config.json"
    settings = json.loads(config_path.read_text()) if config_path.exists() else {}
    eos = settings.get("eos_token_id", tokenizer.eos_token_id)
    return [eos] if isinstance(eos, int) else eos or []


class TextCheckpoint:
    def __init__(self, directory: Path, *, tokenwise=False):
        self.tokenwise = tokenwise
        self.directory = directory
        config = json.loads((directory / "config.json").read_text())
        self.config = config.get("text_config", config)
        self.qwen4 = self.config.get("model_type") == "qwen4_moe_text"
        self.name = "Qwen4-35B-A3B" if self.qwen4 else "Qwen3.8-27B"

    def device(self, requested, parser):
        if self.qwen4:
            if requested == "cuda":
                parser.error("Qwen4 currently requires CPU")
            return "cpu"
        if self.tokenwise:
            parser.error("--qwen4-tokenwise requires a Qwen4 checkpoint")
        if requested == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA device unavailable")
        return requested or ("cuda" if torch.cuda.is_available() else "cpu")

    def tokenizer(self):
        compat = self.directory / "tokenizer-compat"
        path = compat if self.qwen4 and compat.is_dir() else self.directory
        return AutoTokenizer.from_pretrained(path, local_files_only=True)

    def qwen4_runner(self, tokenizer, positions, *, block_size=16, kv_blocks=None):
        from .models.qwen4_text import load_qwen4_text
        from .qwen4_runner import Qwen4Runner

        blocks = kv_blocks or (positions + block_size - 1) // block_size
        model = load_qwen4_text(self.directory, tokenwise=self.tokenwise)
        return Qwen4Runner(model, tokenizer_vocab_size=len(tokenizer), kv_blocks=blocks, block_size=block_size)

    def chat_runner(self, device, context_limit, *, cache_prefix=False):
        tokenizer = self.tokenizer()
        tokenizer.get_chat_template()
        if self.qwen4:
            limit = min(context_limit, self.config["max_position_embeddings"])
            runner = self.qwen4_runner(tokenizer, limit)
        else:
            cfg = AutoConfig.from_pretrained(self.directory, local_files_only=True).get_text_config()
            limit = min(context_limit, cfg.max_position_embeddings)
            model = load_text_model(self.directory, device=device)
            runner = TorchRunner(model, tokenizer_vocab_size=len(tokenizer), max_cache_tokens=limit,
                                 prefix_cache_entries=int(cache_prefix), prefix_interval=256 if cache_prefix else None)
        capacity = runner.kv_capacity
        return runner, tokenizer, min(limit, capacity.num_blocks * capacity.block_size)
