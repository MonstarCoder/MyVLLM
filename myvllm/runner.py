"""Execute requests on the PyTorch device holding the model weights."""
from contextlib import ExitStack

import torch

from myvllm.cache.prefix import PrefixCache
from myvllm.cache.gdn_pool import GDNStatePool
from myvllm.cache.paged_kv import PagedKVCache, cache_block_count
from myvllm.models.qwen_text import AttentionState, LayerState, PackedBatch, QwenText
from myvllm.sampling.sampler import Sampler
from myvllm.engine.scheduler import BatchItem, KVCapacity, Phase


def verify_greedy(item: BatchItem, logits: torch.Tensor) -> tuple[int, ...]:
    """Accept the matching prefix and emit the first correction or bonus token."""
    peaks, targets = logits.max(dim=-1)
    ids = targets.masked_fill(~torch.isfinite(peaks), -1).tolist()
    confirmed = []
    for row, token in enumerate(ids):
        if token < 0:
            raise ValueError("invalid target logits in greedy verification")
        confirmed.append(token)
        if token in item.eos_ids or row + 1 == len(ids) or token != item.token_ids[row + 1]:
            break
    return tuple(confirmed)


class TorchRunner:
    def __init__(self, model: QwenText, *, tokenizer_vocab_size: int | None = None,
                 kv_cache: str = "paged", kv_blocks: int | None = None,
                 block_size: int | None = None, max_cache_tokens: int | None = None,
                 prefix_cache_entries: int = 0, prefix_interval: int | None = None):
        self.model = model
        self._vocab_size = model.lm_head.out_features if tokenizer_vocab_size is None else tokenizer_vocab_size
        if not 1 <= self._vocab_size <= model.lm_head.out_features:
            raise ValueError("tokenizer vocabulary must fit the model output head")
        self.device = model.embed_tokens.weight.device
        if kv_cache not in ("paged", "contiguous"):
            raise ValueError("kv_cache must be paged or contiguous")
        self.kv_capacity = None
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
            self.kv_capacity = KVCapacity(kv_blocks, block_size)
            self.paged_kv = PagedKVCache(model, num_blocks=kv_blocks, block_size=block_size)
        elif kv_blocks is not None or block_size is not None or max_cache_tokens is not None:
            raise ValueError("KV pool options require paged KV cache")
        self.gdn_pool = GDNStatePool(len(model.layers))
        if type(prefix_cache_entries) is not int or prefix_cache_entries < 0:
            raise ValueError("prefix_cache_entries must be a non-negative integer")
        self.prefix_cache = None
        self.prefix_interval = 0
        if prefix_cache_entries:
            if self.paged_kv is None:
                raise ValueError("prefix caching requires paged KV")
            interval = block_size if prefix_interval is None else prefix_interval
            if type(interval) is not int or interval < 1 or interval % block_size:
                raise ValueError("prefix_interval must be a positive multiple of block_size")
            self.prefix_interval = interval
            self.prefix_cache = PrefixCache(self.paged_kv, self.gdn_pool, block_size, interval, prefix_cache_entries)
        elif prefix_interval is not None:
            raise ValueError("prefix_interval requires positive prefix_cache_entries")
        self._requests: dict[int, tuple[int, tuple[LayerState, ...], torch.Generator | None]] = {}

    def _precision(self) -> str:
        if torch.is_autocast_enabled(self.device.type):
            return str(torch.get_autocast_dtype(self.device.type))
        return "native"

    def prepare_prefill(self, request_id: int, prompt: tuple[int, ...]) -> int:
        return self._with_eviction(self._prepare_prefill, request_id, prompt)

    def _prepare_prefill(self, request_id: int, prompt: tuple[int, ...]) -> int:
        try:
            start, slot = self.prefix_cache.prepare(request_id, prompt, self._precision())
            if slot is not None:
                self._requests[request_id] = start, tuple(slot), None
            elif start == 0:
                self._requests.pop(request_id, None)
            return start
        except BaseException:
            self.release(request_id)
            raise

    def _with_eviction(self, operation, *args):
        # Both attaching a CUDA page table and allocating model workspace can
        # fail while checkpoints still hold device memory. Unwind before retry.
        while True:
            try:
                return operation(*args)
            except torch.OutOfMemoryError:
                if not self.prefix_cache.evict_oldest():
                    raise
                self.gdn_pool.discard_idle()

    @torch.inference_mode()
    def execute(self, batch: tuple[BatchItem, ...]) -> dict[int, int | tuple[int, ...]]:
        if self.prefix_cache is None:
            return self._execute_batch(batch)
        results = self._with_eviction(self._execute_batch, batch)
        precision = self._precision()
        for item in batch:
            if item.phase == Phase.PREFILL:
                end = item.position + len(item.token_ids)
                self.prefix_cache.commit(item.request_id, end, item.sample, precision)
        return results

    def _forward_batch(self, batch, sources, slots, replays):
        if len(batch) == 1:
            item = batch[0]
            tokens = torch.tensor(item.token_ids, device=self.device)
            if item.verifies_draft:
                hidden, state = self.model(tokens, item.position, sources[0], gdn_slot=slots[0], replays=replays)
                return self.model.lm_head(hidden), [state]
            hidden, state = self.model(tokens, item.position, sources[0], gdn_slot=slots[0])
            logits = (self.model.lm_head(hidden[-1]),) if item.sample else ()
            return logits, [state]

        ids, positions, spans, sample_rows = [], [], [], []
        for item in batch:
            start = len(ids)
            ids.extend(item.token_ids)
            spans.append(slice(start, len(ids)))
            positions.extend(range(item.position, item.position + len(item.token_ids)))
            if item.verifies_draft:
                sample_rows.extend(range(start, len(ids)))
            elif item.sample:
                sample_rows.append(len(ids) - 1)
        packed = PackedBatch(torch.tensor(positions, device=self.device), spans, sources, slots, replays)
        hidden, states = self.model(torch.tensor(ids, device=self.device), packed=packed)
        if not sample_rows:
            return (), states
        if len(sample_rows) == 1:
            row = sample_rows[0]
            hidden = hidden[row:row + 1]
        elif len(sample_rows) != len(ids):
            hidden = hidden.index_select(0, torch.tensor(sample_rows, device=self.device))
        return self.model.lm_head(hidden), states

    def _execute_batch(self, batch: tuple[BatchItem, ...]) -> dict[int, int | tuple[int, ...]]:
        if not batch:
            return {}
        results = {}
        updates = {}
        sources, slots = [], []
        rngs = {}
        replays = None
        with ExitStack() as reservations:
            for index, item in enumerate(batch):
                if item.verifies_draft:
                    if (item.phase is not Phase.DECODE or not item.sample or not item.sampling_params.greedy
                            or item.position < 1 or len(item.token_ids) < 2):
                        raise ValueError("verification requires a live greedy decode request")
                    if replays is None:
                        replays = [None] * len(batch)
                    replays[index] = []
                if item.request_id in rngs:
                    raise ValueError(f"duplicate request {item.request_id} in batch")
                position, states, rng = self._requests.get(item.request_id, (0, (), None))
                if position != item.position:
                    raise ValueError(f"cache position mismatch for request {item.request_id}")
                if self.paged_kv is not None:
                    if self.prefix_cache is not None:
                        self.prefix_cache.make_room(position, len(item.token_ids))
                    states = reservations.enter_context(self.paged_kv.reserve(
                        item.request_id, position, len(item.token_ids), states))
                slots.append(reservations.enter_context(self.gdn_pool.reserve(item.request_id)))
                sources.append(states)
                rngs[item.request_id] = rng

            logits, next_states = self._forward_batch(batch, sources, slots, replays)
            row = 0
            for index, (item, state) in enumerate(zip(batch, next_states)):
                rng = rngs[item.request_id]
                count = len(item.token_ids)
                if item.verifies_draft:
                    confirmed = verify_greedy(item, logits[row:row + count, :self._vocab_size])
                    row += count
                    if len(confirmed) < count:
                        count = len(confirmed)
                        end = item.position + count
                        for replay in replays[index]:
                            replay.restore(count)
                        if self.paged_kv is not None:
                            self.paged_kv.trim(item.request_id, end)
                        else:
                            state = tuple(AttentionState(s.keys[:, :end], s.values[:, :end])
                                          if isinstance(s, AttentionState) else s for s in state)
                    results[item.request_id] = confirmed
                elif item.sample:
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
                    results[item.request_id] = Sampler.sample(logits[row][:self._vocab_size], params, generator=rng)
                    row += 1
                updates[item.request_id] = item.position + count, state, rng
            self._requests.update(updates)
        return results

    def release(self, request_id: int) -> None:
        self._requests.pop(request_id, None)
        if self.prefix_cache is not None:
            self.prefix_cache.release(request_id)
        self.gdn_pool.release(request_id)
        if self.paged_kv is not None:
            self.paged_kv.release(request_id)
