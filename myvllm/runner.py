"""Execute requests on the PyTorch device holding the model weights."""
from contextlib import ExitStack

import torch

from myvllm.cache.gdn_pool import GDNStatePool
from myvllm.cache.paged_kv import PagedKVCache, cache_block_count
from myvllm.models.qwen_text import LayerState, QwenText
from myvllm.sampling.sampler import Sampler
from myvllm.engine.scheduler import BatchItem


class TorchRunner:
    def __init__(self, model: QwenText, *, tokenizer_vocab_size: int | None = None,
                 kv_cache: str = "paged", kv_blocks: int | None = None,
                 block_size: int | None = None, max_cache_tokens: int | None = None):
        self.model = model
        self._vocab_size = model.lm_head.out_features if tokenizer_vocab_size is None else tokenizer_vocab_size
        if not 1 <= self._vocab_size <= model.lm_head.out_features:
            raise ValueError("tokenizer vocabulary must fit the model output head")
        self.device = model.embed_tokens.weight.device
        if kv_cache not in ("paged", "contiguous"):
            raise ValueError("kv_cache must be paged or contiguous")
        self.paged_kv = None
        if kv_cache == "paged":
            if block_size is None:
                block_size = 256 if self.device.type == "cuda" else 16
            if type(block_size) is not int or block_size < 1:
                raise ValueError("block_size must be a positive integer")
            if max_cache_tokens is not None and (type(max_cache_tokens) is not int or max_cache_tokens < 1):
                raise ValueError("max_cache_tokens must be a positive integer")
            if kv_blocks is None:
                kv_blocks = cache_block_count(model, block_size, max_cache_tokens)
            self.paged_kv = PagedKVCache(model, num_blocks=kv_blocks, block_size=block_size)
        elif kv_blocks is not None or block_size is not None or max_cache_tokens is not None:
            raise ValueError("KV pool options require paged KV cache")
        self.gdn_pool = GDNStatePool(len(model.layers))
        self._requests: dict[int, tuple[int, tuple[LayerState, ...], torch.Generator | None]] = {}

    @torch.inference_mode()
    def execute(self, batch: tuple[BatchItem, ...]) -> dict[int, int]:
        results = {}
        updates = {}
        with ExitStack() as reservations:
            for item in batch:
                if item.request_id in updates:
                    raise ValueError(f"duplicate request {item.request_id} in batch")
                position, states, rng = self._requests.get(item.request_id, (0, (), None))
                if position != item.position:
                    raise ValueError(f"cache position mismatch for request {item.request_id}")
                if self.paged_kv is not None:
                    states = reservations.enter_context(self.paged_kv.reserve(
                        item.request_id, position, len(item.token_ids), states))
                slot = reservations.enter_context(self.gdn_pool.reserve(item.request_id))
                tokens = torch.tensor(item.token_ids, device=self.device)
                hidden, states = self.model(tokens, position, states, gdn_slot=slot)
                if item.sample:
                    params = item.sampling_params
                    if not params.greedy:
                        # Commit RNG progress with cache progress only after the batch succeeds.
                        if rng is None:
                            rng = torch.Generator(device=self.device)
                            if params.seed is None:
                                rng.seed()
                            else:
                                rng.manual_seed(params.seed)
                        else:
                            rng = rng.clone_state()
                    logits = self.model.lm_head(hidden[-1])
                    results[item.request_id] = Sampler.sample(logits[:self._vocab_size], params, generator=rng)
                updates[item.request_id] = position + len(item.token_ids), states, rng
            self._requests.update(updates)
        return results

    def release(self, request_id: int) -> None:
        self._requests.pop(request_id, None)
        self.gdn_pool.release(request_id)
        if self.paged_kv is not None:
            self.paged_kv.release(request_id)
