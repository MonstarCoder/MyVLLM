"""Synchronous request lifecycle. The caller supplies the execution backend."""

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain, count
from typing import Protocol

from myvllm.sampling.params import SamplingParams
from myvllm.engine.ngram import NgramHistory, lookup_bounds
from myvllm.engine.scheduler import BatchItem, Phase, Request, plan_batch


class ModelRunner(Protocol):
    def execute(self, batch: tuple[BatchItem, ...]) -> Mapping[int, int | tuple[int, ...]]:
        """Return one ID per sampled item, or confirmed IDs for a draft verification."""
        ...


@dataclass(frozen=True)
class TokenEvent:
    request_id: int
    token_id: int
    finished: bool


class Engine:
    def __init__(self, runner: ModelRunner, *, token_budget: int, eos_ids: Sequence[int] = (),
                 prefill_chunk_size: int | None = None, draft_tokens: int = 0,
                 prompt_lookup_min: int | None = None, prompt_lookup_max: int | None = None,
                 draft_method: str = "ngram", overlap_scheduling: bool = False):
        if token_budget < 1:
            raise ValueError("token_budget must be positive")
        if prefill_chunk_size is not None and (type(prefill_chunk_size) is not int or prefill_chunk_size < 1):
            raise ValueError("prefill_chunk_size must be a positive integer")
        if type(draft_tokens) is not int or draft_tokens < 0:
            raise ValueError("draft_tokens must be a non-negative integer")
        if draft_method not in ("ngram", "mtp", "dflash2"):
            raise ValueError("draft_method must be ngram, mtp or dflash2")
        self._mtp = draft_method == "mtp" and draft_tokens > 0
        if self._mtp and not getattr(runner, "supports_mtp", False):
            raise ValueError("MTP requires a runner with native MTP weights")
        self._dflash = draft_method == "dflash2" and draft_tokens > 0
        if self._dflash:
            drafter = getattr(runner, "dflash2", None)
            if drafter is None or draft_tokens >= drafter.block_size:
                raise ValueError("DFlash2 needs a draft checkpoint and draft_tokens below its block size")
        self._lookup_bounds = lookup_bounds(prompt_lookup_min, prompt_lookup_max)
        self._draft_tokens = draft_tokens
        self._prefill_chunk_size = prefill_chunk_size
        self._release = getattr(runner, "release", None)
        self._checkpoint_interval = getattr(runner, "prefix_interval", 0)
        self._prepare_prefill = runner.prepare_prefill if self._checkpoint_interval else None
        self._prepare_mtp_prefill = runner.prepare_mtp_prefill if self._mtp and self._checkpoint_interval else None
        self._kv_capacity = getattr(runner, "kv_capacity", None)
        self._claimed_blocks = 0
        self._runner = runner
        self._token_budget = token_budget
        self._eos_ids = frozenset(eos_ids)
        self._waiting: OrderedDict[int, Request] = OrderedDict()
        self._running: OrderedDict[int, Request] = OrderedDict()
        self._service_order = count()
        self._ids = count()
        self._execute_ahead = None
        self._prepared_batch = None
        if overlap_scheduling and not draft_tokens and not self._checkpoint_interval:
            self._execute_ahead = getattr(runner, "execute_with_lookahead", None)


    def add_request(self, prompt: Sequence[int], *, max_new_tokens: int,
                    sampling_params: SamplingParams = SamplingParams()) -> int:
        """Queue a tokenized prompt and return its engine-local ID."""
        tokens = tuple(prompt)
        if not tokens or max_new_tokens < 1:
            raise ValueError("prompt must contain tokens and max_new_tokens must be positive")
        request_id = next(self._ids)
        positions = len(tokens) + max_new_tokens - 1
        claim = self._kv_capacity.claim(positions) if self._kv_capacity else 0
        history = None
        can_draft = self._draft_tokens > 0 and self._token_budget > 1 and sampling_params.greedy and max_new_tokens > 2
        if can_draft and not (self._mtp or self._dflash):
            history = NgramHistory(tokens, *self._lookup_bounds)
        self._waiting[request_id] = Request(
            request_id, tokens, max_new_tokens, sampling_params=sampling_params, kv_claim=claim,
            service_order=next(self._service_order),
            history=history, uses_mtp=can_draft and self._mtp, uses_dflash=can_draft and self._dflash,
        )
        self._prepared_batch = None
        return request_id

    def cancel_request(self, request_id: int) -> bool:
        """Remove a request between steps and release any allocated state."""
        if request_id not in self._waiting and request_id not in self._running:
            return False
        self._remove_request(request_id)
        self._prepared_batch = None
        return True

    def _remove_request(self, request_id: int) -> None:
        if self._release is not None:
            self._release(request_id)
        if request_id in self._running:
            self._claimed_blocks -= self._running.pop(request_id).kv_claim
        else:
            del self._waiting[request_id]

    @property
    def has_requests(self) -> bool:
        return bool(self._running or self._waiting)

    def _plan(self, running, waiting, claimed):
        available = self._kv_capacity.num_blocks - claimed if self._kv_capacity else None
        return plan_batch(running, waiting, self._token_budget,
                          available_blocks=available, prefill_chunk_size=self._prefill_chunk_size,
                          draft_tokens=self._draft_tokens, eos_ids=self._eos_ids, kv_capacity=self._kv_capacity,
                          checkpoint_interval=self._checkpoint_interval, prepare_prefill=self._prepare_prefill,
                          prepare_mtp_prefill=self._prepare_mtp_prefill)

    def _plan_ahead(self, batch):
        """Project one ordinary step using copies of just the scheduled requests."""
        touched = set()
        advanced = []
        claimed = self._claimed_blocks
        # Updated requests move behind every existing request, in batch order.
        order = max((next(reversed(queue.values())).service_order for queue in
                     (self._running, self._waiting) if queue), default=-1) + 1
        for item in batch:
            key = item.request_id
            touched.add(key)
            req = self._running.get(key)
            if req is None:
                req = self._waiting[key]
                claimed += req.kv_claim
            generated = req.generated + int(item.sample)
            if generated == req.max_new_tokens:
                claimed -= req.kv_claim
                continue
            advanced.append(replace(req, computed=item.position + len(item.token_ids),
                                    generated=generated, last_token=-1 if item.sample else req.last_token,
                                    service_order=order))
            order += 1
        running = (r for key, r in self._running.items() if key not in touched)
        waiting = (r for key, r in self._waiting.items() if key not in touched)
        return self._plan(chain(running, advanced), waiting, claimed)

    def step(self) -> list[TokenEvent]:
        batch = self._prepared_batch
        self._prepared_batch = None
        if batch is None:
            batch = self._plan(self._running.values(), self._waiting.values(), self._claimed_blocks)
        else:
            # Tokens unavailable during lookahead become known after the previous step.
            batch = tuple(replace(item, token_ids=(self._running[item.request_id].last_token,))
                          if item.phase is Phase.DECODE and item.token_ids == (-1,) else item for item in batch)
        if not batch:
            return []
        following = None
        if self._execute_ahead is None:
            sampled = dict(self._runner.execute(batch))
        else:
            def prepare():
                nonlocal following
                following = self._plan_ahead(batch)
            sampled = dict(self._execute_ahead(batch, prepare))
        expected_count = 0
        for item in batch:
            if not item.sample:
                continue
            expected_count += 1
            result = sampled.get(item.request_id)
            if item.verifies_draft or item.draft_limit:
                if (not isinstance(result, tuple) or not 1 <= len(result) <= len(item.token_ids) + item.draft_limit
                        or (item.verifies_draft and result[:-1] != item.token_ids[1:len(result)])
                        or any(type(token) is not int or token < 0 for token in result)
                        or any(token in self._eos_ids for token in result[:-1])):
                    raise ValueError("invalid greedy verification result")
            elif type(result) is not int or result < 0:
                raise ValueError("ordinary sampling requires one token ID")
        if len(sampled) != expected_count:
            raise ValueError("runner returned token IDs for an unexpected set of requests")
        events = []
        for item in batch:
            request = self._running.get(item.request_id)
            if request is None:
                request = self._waiting.pop(item.request_id)
                self._running[item.request_id] = request
                self._claimed_blocks += request.kv_claim
            result = sampled.get(item.request_id)
            count = len(result) if isinstance(result, tuple) else len(item.token_ids)
            request.computed = item.position + count
            if item.sample:
                tokens = result if isinstance(result, tuple) else (result,)
                if request.history is not None:
                    request.history.extend(tokens)
                request.last_token = tokens[-1]
                for token in tokens:
                    request.generated += 1
                    finished = request.generated == request.max_new_tokens or token in self._eos_ids
                    events.append(TokenEvent(item.request_id, token, finished))
                if finished:
                    if request.generated < request.max_new_tokens:
                        following = None  # Unexpected EOS changes both membership and admission.
                    self._remove_request(item.request_id)
                    continue
            request.service_order = next(self._service_order)
            self._running.move_to_end(item.request_id)
        self._prepared_batch = following
        return events
