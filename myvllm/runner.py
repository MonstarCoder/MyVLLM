"""Execute requests on the PyTorch device holding the model weights."""
from contextlib import ExitStack
from dataclasses import replace

import torch
import torch.distributed as dist

from myvllm.cache.prefix import PrefixCache
from myvllm.cache.gdn_pool import GDNStatePool
from myvllm.cache.paged_kv import PagedKVCache, cache_block_count
from myvllm.models.decode_graph import DecodeGraphs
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
                 prefix_cache_entries: int = 0, prefix_interval: int | None = None, dflash2=None,
                 decode_graph_buckets: tuple[int, ...] = ()):
        self.model = model
        self.tp_group = getattr(model, "tp_group", None)
        self.samples_here = self.tp_group is None or dist.get_rank(self.tp_group) == 0
        if self.tp_group is not None and (prefix_cache_entries or dflash2 is not None or decode_graph_buckets):
            raise ValueError("TP runner supports eager generation without prefix sharing or draft models")
        self.decode_graphs = DecodeGraphs(model, decode_graph_buckets) if decode_graph_buckets else None
        self.supports_mtp = getattr(model, "mtp", None) is not None
        self._mtp_states = {}
        self.dflash2 = dflash2
        self._draft_contexts = {}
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
                draft_bytes = dflash2.cache_budget_per_token() if dflash2 is not None else 0
                try:
                    kv_blocks = cache_block_count(model, block_size, max_cache_tokens,
                                                 draft_bytes_per_token=draft_bytes)
                except MemoryError:
                    if self.tp_group is None:
                        raise
                    kv_blocks = 0
                if self.tp_group is not None:
                    capacity = torch.tensor(kv_blocks, device=self.device)
                    dist.all_reduce(capacity, op=dist.ReduceOp.MIN, group=self.tp_group)
                    kv_blocks = int(capacity)
                    if kv_blocks < 1:
                        raise MemoryError("auto KV budget cannot hold one block on every TP rank")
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

    @property
    def execute_with_lookahead(self):
        # A subclass that changes execute() owns its dispatch semantics.
        if (self.tp_group is None and self.device.type == "cuda" and self.prefix_cache is None
                and type(self).execute is TorchRunner.execute):
            return self._execute_with_lookahead
        return None

    @torch.inference_mode()
    def _execute_with_lookahead(self, batch, prepare):
        return self._execute_batch(batch, after_forward=prepare)

    def _precision(self) -> str:
        if torch.is_autocast_enabled(self.device.type):
            return str(torch.get_autocast_dtype(self.device.type))
        return "native"

    def prepare_prefill(self, request_id: int, prompt: tuple[int, ...]) -> int:
        return self._with_eviction(self._prepare_prefill, request_id, prompt)

    def prepare_mtp_prefill(self, request_id: int, prompt: tuple[int, ...]) -> int:
        return self._with_eviction(self._prepare_prefill, request_id, prompt, True)

    def _prepare_prefill(self, request_id: int, prompt: tuple[int, ...], mtp: bool = False) -> int:
        try:
            start, slot = self.prefix_cache.prepare(request_id, prompt, self._precision(), mtp=mtp)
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
            if item.phase == Phase.PREFILL and not item.uses_dflash:
                end = item.position + len(item.token_ids)
                successor = None
                if item.uses_mtp:
                    successor = results[item.request_id] if item.sample else item.next_prompt_token
                self.prefix_cache.commit(item.request_id, end, item.sample, precision, successor)
        return results

    def _forward_batch(self, batch, sources, slots, replays, mtp_rows, captured):
        graph = self.decode_graphs.select(batch) if self.decode_graphs is not None else None
        if graph is not None:
            self.decode_graphs.replays += 1
        if len(batch) == 1:
            item = batch[0]
            tokens = torch.tensor(item.token_ids, device=self.device)
            if item.verifies_draft:
                hidden, state = self.model(tokens, item.position, sources[0], gdn_slot=slots[0], replays=replays, captured=captured)
                if mtp_rows is not None:
                    mtp_rows.append(hidden)
                return self.model.lm_head(hidden), [state]
            hidden, state = self.model(tokens, item.position, sources[0], gdn_slot=slots[0], captured=captured,
                                       decode_graph=graph)
            if mtp_rows is not None:
                mtp_rows.append(hidden)
            if self.tp_group is not None:
                return (hidden, [len(hidden) - 1] if item.sample else []), [state]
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
        hidden, states = self.model(torch.tensor(ids, device=self.device), packed=packed, captured=captured,
                                    decode_graph=graph)
        if mtp_rows is not None:
            mtp_rows.extend(hidden[span] for span in spans)
        if self.tp_group is not None:
            return (hidden, sample_rows), states
        return self._project_rows(hidden, sample_rows), states

    def _project_rows(self, hidden, sample_rows):
        if not sample_rows:
            return ()
        if len(sample_rows) == 1:
            row = sample_rows[0]
            hidden = hidden[row:row + 1]
        elif len(sample_rows) != len(hidden):
            hidden = hidden.index_select(0, torch.tensor(sample_rows, device=self.device))
        return self.model.lm_head(hidden)

    def _sample_row(self, logits, params, rng):
        # Clone committed RNG state so a failed batch can retry the same draw.
        if not params.greedy:
            if rng is None:
                rng = torch.Generator(device=self.device)
                if params.seed is None:
                    rng.seed()
                else:
                    rng.manual_seed(params.seed)
            else:
                rng = rng.clone_state()
        return Sampler.sample(logits[:self._vocab_size], params, generator=rng), rng

    def _tp_sample(self, hidden, rows, batch, rngs):
        """Only the leader projects and samples. Every rank commits the same IDs or error."""
        if not rows:
            return {}
        sampled = [item for item in batch if item.sample]
        ids = torch.empty(len(rows), device=self.device, dtype=torch.long)
        cause = None
        if self.samples_here:
            try:
                logits = self._project_rows(hidden, rows)
                if all(item.sampling_params.greedy for item in sampled):
                    peaks = logits.new_empty(len(rows))
                    torch.max(logits[:, :self._vocab_size], dim=-1, out=(peaks, ids))
                    ids.masked_fill_(~torch.isfinite(peaks), -1)
                else:
                    tokens = []
                    for row, item in zip(logits, sampled):
                        key = item.request_id
                        token, rngs[key] = self._sample_row(row, item.sampling_params, rngs[key])
                        tokens.append(token)
                    ids.copy_(torch.as_tensor(tokens))
            except (ValueError, RuntimeError, MemoryError) as exc:
                # Encode a recoverable leader-only failure in the already allocated message.
                cause = exc
                if isinstance(exc, (torch.OutOfMemoryError, MemoryError)):
                    ids.fill_(-2)
                elif isinstance(exc, ValueError):
                    ids.fill_(-1)
                else:
                    ids.fill_(-3)
        dist.broadcast(ids, src=dist.get_global_rank(self.tp_group, 0), group=self.tp_group)
        tokens = ids.tolist()
        if -2 in tokens:
            raise torch.OutOfMemoryError("output allocation failed on TP sampling rank") from cause
        if -3 in tokens:
            raise RuntimeError("output projection or sampling failed on TP sampling rank") from cause
        if -1 in tokens:
            raise ValueError("invalid logits or sampling parameters on TP sampling rank") from cause
        return {item.request_id: token for item, token in zip(sampled, tokens)}

    def _execute_batch(self, batch: tuple[BatchItem, ...], after_forward=None) -> dict[int, int | tuple[int, ...]]:
        if not batch:
            return {}
        if self.tp_group is not None and any(item.verifies_draft or item.uses_mtp or item.uses_dflash for item in batch):
            raise ValueError("TP runner supports ordinary prefill and decode")
        results = {}
        updates = {}
        sources, slots = [], []
        rngs = {}
        replays = None
        mtp_rows = [] if any(item.uses_mtp for item in batch) else None
        captured = None
        if self.dflash2 is not None and any(item.uses_dflash for item in batch):
            captured = dict.fromkeys(self.dflash2.target_layer_ids)
        draft_updates = {}
        expanded = list(batch) if mtp_rows is not None or captured is not None else batch
        mtp_views = {}
        mtp_updates = {}
        with ExitStack() as reservations:
            for index, item in enumerate(batch):
                if item.request_id in rngs:
                    raise ValueError(f"duplicate request {item.request_id} in batch")
                position, states, rng = self._requests.get(item.request_id, (0, (), None))
                if position != item.position:
                    raise ValueError(f"cache position mismatch for request {item.request_id}")
                reserved = len(item.token_ids) + item.draft_limit
                if self.paged_kv is not None:
                    if self.prefix_cache is not None:
                        self.prefix_cache.make_room(position, reserved)
                    states = reservations.enter_context(self.paged_kv.reserve(
                        item.request_id, position, reserved, states, mtp=item.uses_mtp))
                if item.uses_mtp:
                    previous, cache = self._mtp_states.get(item.request_id, (None, None))
                    if self.paged_kv is not None:
                        cache, states = states[-1], states[:-1]
                    mtp_views[item.request_id] = cache
                if item.draft_limit:
                    if item.uses_mtp:
                        drafts = self.model.mtp.propose(self.model, previous, cache, position, item.mtp_limit,
                                                        self._vocab_size)
                    else:
                        drafts = self.dflash2.propose(self.model, self._draft_contexts[item.request_id], position,
                                                      item.token_ids[0], item.dflash_limit, self._vocab_size)
                    item = replace(item, token_ids=item.token_ids + drafts, verifies_draft=True)
                    expanded[index] = item
                if item.verifies_draft:
                    if (item.phase is not Phase.DECODE or not item.sample or not item.sampling_params.greedy
                            or item.position < 1 or len(item.token_ids) < 2):
                        raise ValueError("verification requires a live greedy decode request")
                    if replays is None:
                        replays = [None] * len(batch)
                    replays[index] = []
                slots.append(reservations.enter_context(self.gdn_pool.reserve(item.request_id)))
                sources.append(states)
                rngs[item.request_id] = rng

            logits, next_states = self._forward_batch(expanded, sources, slots, replays, mtp_rows, captured)
            if after_forward is not None:
                # Device work is enqueued. Plan before sampling reads GPU results on the host.
                after_forward()
            if self.tp_group is not None:
                results = self._tp_sample(*logits, batch, rngs)
            packed_start = 0
            row = 0
            for index, (item, state) in enumerate(zip(expanded, next_states)):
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
                elif item.sample and self.tp_group is None:
                    results[item.request_id], rng = self._sample_row(logits[row], item.sampling_params, rng)
                    row += 1
                if item.uses_mtp:
                    draft_state = self._advance_mtp(item, count, results.get(item.request_id), mtp_rows[index],
                                                    mtp_views[item.request_id])
                    mtp_updates[item.request_id] = draft_state
                if item.uses_dflash:
                    result = results.get(item.request_id)
                    produced = len(result) if isinstance(result, tuple) else int(result is not None)
                    last = result[-1] if isinstance(result, tuple) else result
                    if item.remaining - produced > 1 and last not in item.eos_ids:
                        span = slice(packed_start, packed_start + count)
                        draft_updates[item.request_id] = self.dflash2.extend_context(
                            captured, span, item.position, self._draft_contexts.get(item.request_id))
                packed_start += len(item.token_ids)
                updates[item.request_id] = item.position + count, state, rng
            self._requests.update(updates)
            self._mtp_states.update(mtp_updates)
            self._draft_contexts.update(draft_updates)
        return results

    def _advance_mtp(self, item, count, result, hidden, cache):
        """Overwrite tentative draft rows with the target's confirmed hidden/token pairs."""
        if item.sample:
            outputs = result if isinstance(result, tuple) else (result,)
            successor = outputs[-1]
            predict = item.remaining - len(outputs) > 1 and successor not in item.eos_ids
            publish = (item.phase is Phase.PREFILL and self.prefix_cache is not None
                       and (item.position + count) % self.prefix_interval == 0)
            if not predict and not publish:
                return None, None
        else:
            successor = item.next_prompt_token
            predict = False
        shifted = item.token_ids[1:count] + (successor,)
        embedding = self.model.embed_tokens(torch.tensor(shifted, device=self.device))
        return self.model.mtp.extend(hidden[:count], embedding, item.position, cache, predict=predict)

    def release(self, request_id: int) -> None:
        self._draft_contexts.pop(request_id, None)
        self._mtp_states.pop(request_id, None)
        self._requests.pop(request_id, None)
        if self.prefix_cache is not None:
            self.prefix_cache.release(request_id)
        self.gdn_pool.release(request_id)
        if self.paged_kv is not None:
            self.paged_kv.release(request_id)
