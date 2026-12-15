"""CPU ModelRunner for Qwen4. A batch shares the KV pool and commits atomically."""
from contextlib import ExitStack

import torch

from .cache.paged_kv import PagedKVCache
from .engine.scheduler import BatchItem, KVCapacity
from .models.qwen4_text import Qwen4State, Qwen4Text
from .sampling.sampler import Sampler


class Qwen4Runner:
    def __init__(self, model: Qwen4Text, *, kv_blocks: int, block_size: int = 16,
                 tokenizer_vocab_size: int | None = None):
        self.model = model
        self._vocab_size = model.lm_head.out_features if tokenizer_vocab_size is None else tokenizer_vocab_size
        if not 1 <= self._vocab_size <= model.lm_head.out_features:
            raise ValueError("tokenizer vocabulary must fit the model output head")
        self.paged_kv = PagedKVCache(model, num_blocks=kv_blocks, block_size=block_size)
        self.kv_capacity = KVCapacity(kv_blocks, block_size)
        self._requests: dict[int, tuple[int, Qwen4State, torch.Generator | None]] = {}

    @torch.inference_mode()
    def execute(self, batch: tuple[BatchItem, ...]) -> dict[int, int]:
        updates, results = {}, {}
        with ExitStack() as reservations:
            for item in batch:
                key = item.request_id
                if item.verifies_draft or item.uses_mtp or item.uses_dflash:
                    raise ValueError("Qwen4 supports ordinary prefill and decode")
                if key in updates:
                    raise ValueError(f"duplicate request {key} in batch")
                position, states, rng = self._requests.get(key, (0, (), None))
                if position != item.position:
                    raise ValueError(f"cache position mismatch for request {key}")
                n = len(item.token_ids)
                pages = reservations.enter_context(self.paged_kv.reserve(key, position, n, ()))
                hidden, states = self.model(torch.tensor(item.token_ids), position, states, pages)
                if item.sample:
                    logits = self.model.lm_head(hidden[-1:])[0, :self._vocab_size]
                    results[key], rng = Sampler.sample_with_state(logits, item.sampling_params, rng)
                updates[key] = position + n, states, rng
        self._requests.update(updates)
        return results

    def release(self, request_id: int) -> None:
        self._requests.pop(request_id, None)
        self.paged_kv.release(request_id)
