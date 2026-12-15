"""CPU Qwen4 runner with atomic batches, shared prefixes and greedy verification."""
from contextlib import ExitStack
from dataclasses import replace

import torch

from .cache.paged_kv import PagedKVCache
from .cache.prefix import PrefixCache
from .engine.scheduler import BatchItem, KVCapacity, Phase
from .models.qwen4_qsa import QSAIndexState
from .models.qwen4_text import Qwen4State, Qwen4Text
from .runner import verify_greedy
from .sampling.sampler import Sampler


def _freeze(state):
    # Completed groups are immutable. Cap the shared index at its current
    # length so each reader forks the storage on its first append.
    if isinstance(state, QSAIndexState):
        return replace(state, capacity=state.length)
    return state


def _precision():
    return str(torch.get_autocast_dtype("cpu")) if torch.is_autocast_enabled("cpu") else "native"


class Qwen4Runner:
    def __init__(self, model: Qwen4Text, *, kv_blocks: int, block_size: int = 16,
                 tokenizer_vocab_size: int | None = None, prefix_cache_entries: int = 0,
                 prefix_interval: int | None = None):
        self.model = model
        self.supports_mtp = hasattr(model, "mtp")
        self._vocab_size = model.lm_head.out_features if tokenizer_vocab_size is None else tokenizer_vocab_size
        if not 1 <= self._vocab_size <= model.lm_head.out_features:
            raise ValueError("tokenizer vocabulary must fit the model output head")
        self.paged_kv = PagedKVCache(model, num_blocks=kv_blocks, block_size=block_size)
        self.kv_capacity = KVCapacity(kv_blocks, block_size)
        self._requests: dict[int, tuple[int, Qwen4State, torch.Generator | None]] = {}
        self._mtp_states = {}
        self.prefix_cache = None
        self.prefix_interval = 0
        if type(prefix_cache_entries) is not int or prefix_cache_entries < 0:
            raise ValueError("prefix_cache_entries must be a non-negative integer")
        if prefix_cache_entries:
            interval = block_size if prefix_interval is None else prefix_interval
            if type(interval) is not int or interval <= 0 or interval % block_size:
                raise ValueError("prefix_interval must be a positive multiple of block_size")
            self.prefix_interval = interval
            self.prefix_cache = PrefixCache(self.paged_kv, None, block_size, interval, prefix_cache_entries)
        elif prefix_interval is not None:
            raise ValueError("prefix_interval requires positive prefix_cache_entries")

    def prepare_mtp_prefill(self, request_id, prompt):
        return self.prepare_prefill(request_id, prompt, mtp=True)

    def prepare_prefill(self, request_id, prompt, *, mtp=False):
        try:
            start, snapshot = self.prefix_cache.prepare(request_id, prompt, _precision(), mtp=mtp)
            if snapshot is not None:
                states, index = snapshot
                self._requests[request_id] = start, states, None
                if mtp:
                    self._mtp_states[request_id] = None, index
            elif start == 0:
                self._requests.pop(request_id, None)
                self._mtp_states.pop(request_id, None)
            return start
        except BaseException:
            self.release(request_id)
            raise

    def _publish(self, item, result):
        key = item.request_id
        end, states, _ = self._requests[key]
        snapshot = successor = None
        if end % self.prefix_interval == 0:
            index = None
            if item.uses_mtp:
                successor = result if item.sample else item.next_prompt_token
                index = _freeze(self._mtp_states[key][1])
            snapshot = tuple(map(_freeze, states)), index
        self.prefix_cache.commit(key, end, item.sample, _precision(), successor, snapshot=snapshot)

    @torch.inference_mode()
    def execute(self, batch: tuple[BatchItem, ...]) -> dict[int, int | tuple[int, ...]]:
        updates, results, mtp_updates = {}, {}, {}
        with ExitStack() as reservations:
            for item in batch:
                key = item.request_id
                if key in updates:
                    raise ValueError(f"duplicate request {key} in batch")
                if (item.uses_dflash or item.dflash_limit or (item.mtp_limit and not item.uses_mtp)
                        or (item.uses_mtp and not self.supports_mtp)):
                    raise ValueError("unsupported Qwen4 draft model")
                position, states, rng = self._requests.get(key, (0, (), None))
                if position != item.position:
                    raise ValueError(f"cache position mismatch for request {key}")
                n = len(item.token_ids) + item.draft_limit
                if self.prefix_cache:
                    self.prefix_cache.make_room(position, n)
                reservation = self.paged_kv.reserve(key, position, n, (), mtp=item.uses_mtp)
                pages = reservations.enter_context(reservation)
                if item.uses_mtp:
                    previous = self._mtp_states.get(key, (None, None))
                    pages, draft_pages = pages[:-1], pages[-1]
                    angles = self.model._angles(position + n)
                    if item.mtp_limit:
                        tokens = self.model.mtp.propose(self.model, previous, draft_pages, position,
                                                        item.mtp_limit, self._vocab_size, angles)
                        item = replace(item, token_ids=item.token_ids + tokens, verifies_draft=True)
                if item.verifies_draft and (item.phase != Phase.DECODE or not item.sample or position < 1
                                            or n < 2 or not item.sampling_params.greedy):
                    raise ValueError("verification requires a live greedy decode request")
                replay = [] if item.verifies_draft else None
                hc = [] if item.uses_mtp else None
                ids = torch.tensor(item.token_ids)
                hidden, updated = self.model(ids, position, states, pages, replay=replay, capture_hc=hc)
                if item.verifies_draft:
                    confirmed = verify_greedy(item, self.model.lm_head(hidden)[:, :self._vocab_size])
                    results[key] = confirmed
                    if len(confirmed) < n:
                        n = len(confirmed)
                        updated = self.model.restore(ids[:n], position, states, replay)
                        self.paged_kv.trim(key, position + n)
                elif item.sample:
                    logits = self.model.lm_head(hidden[-1:])[0, :self._vocab_size]
                    results[key], rng = Sampler.sample_with_state(logits, item.sampling_params, rng)
                if item.uses_mtp:
                    mtp_updates[key] = self._advance_mtp(item, results.get(key), hc[0][:n], previous[1],
                                                         draft_pages, angles)
                updates[key] = position + n, updated, rng
        self._requests.update(updates)
        self._mtp_states.update(mtp_updates)
        if self.prefix_cache:
            for item in batch:
                if item.phase == Phase.PREFILL:
                    try:
                        self._publish(item, results.get(item.request_id))
                    except MemoryError:
                        # Optional snapshot allocation follows a committed batch.
                        self.prefix_cache.release(item.request_id)
        return results

    def _advance_mtp(self, item, result, residual, previous, pages, angles):
        count = len(residual)
        predict = False
        if item.sample:
            outputs = result if isinstance(result, tuple) else (result,)
            successor = outputs[-1]
            predict = item.remaining - len(outputs) > 1 and successor not in item.eos_ids
            publish = (self.prefix_cache and item.phase == Phase.PREFILL
                       and (item.position + count) % self.prefix_interval == 0)
            if not predict and not publish:
                return None, None
        else:
            successor = item.next_prompt_token
        shifted = item.token_ids[1:count] + (successor,)
        embedding = self.model.embed_tokens(torch.tensor(shifted))
        return self.model.mtp.extend(residual, embedding, item.position, previous, pages, angles, predict=predict)

    def release(self, request_id: int) -> None:
        self._requests.pop(request_id, None)
        self._mtp_states.pop(request_id, None)
        if self.prefix_cache:
            self.prefix_cache.release(request_id)
        self.paged_kv.release(request_id)
