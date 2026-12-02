"""Synchronous request lifecycle. The caller supplies the execution backend."""

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import count
from typing import Protocol

from myvllm.sampling.params import SamplingParams
from myvllm.engine.scheduler import BatchItem, Request, plan_batch


class ModelRunner(Protocol):
    def execute(self, batch: tuple[BatchItem, ...]) -> Mapping[int, int]:
        """Return one next-token ID for each item marked for sampling."""
        ...


@dataclass(frozen=True)
class TokenEvent:
    request_id: int
    token_id: int
    finished: bool


class Engine:
    def __init__(self, runner: ModelRunner, *, token_budget: int, eos_ids: Sequence[int] = (),
                 prefill_chunk_size: int | None = None):
        if token_budget < 1:
            raise ValueError("token_budget must be positive")
        if prefill_chunk_size is not None and (type(prefill_chunk_size) is not int or prefill_chunk_size < 1):
            raise ValueError("prefill_chunk_size must be a positive integer")
        self._prefill_chunk_size = prefill_chunk_size
        self._release = getattr(runner, "release", None)
        self._checkpoint_interval = getattr(runner, "prefix_interval", 0)
        self._prepare_prefill = runner.prepare_prefill if self._checkpoint_interval else None
        self._kv_capacity = getattr(runner, "kv_capacity", None)
        self._claimed_blocks = 0
        self._runner = runner
        self._token_budget = token_budget
        self._eos_ids = frozenset(eos_ids)
        self._waiting: OrderedDict[int, Request] = OrderedDict()
        self._running: OrderedDict[int, Request] = OrderedDict()
        self._service_order = count()
        self._ids = count()

    def add_request(self, prompt: Sequence[int], *, max_new_tokens: int,
                    sampling_params: SamplingParams = SamplingParams()) -> int:
        """Queue a tokenized prompt and return its engine-local ID."""
        tokens = tuple(prompt)
        if not tokens or max_new_tokens < 1:
            raise ValueError("prompt must contain tokens and max_new_tokens must be positive")
        request_id = next(self._ids)
        positions = len(tokens) + max_new_tokens - 1
        claim = self._kv_capacity.claim(positions) if self._kv_capacity else 0
        self._waiting[request_id] = Request(
            request_id, tokens, max_new_tokens, sampling_params=sampling_params, kv_claim=claim,
            service_order=next(self._service_order),
        )
        return request_id

    def cancel_request(self, request_id: int) -> bool:
        """Remove a request between steps and release any allocated state."""
        if request_id not in self._waiting and request_id not in self._running:
            return False
        self._remove_request(request_id)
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

    def step(self) -> list[TokenEvent]:
        available = self._kv_capacity.num_blocks - self._claimed_blocks if self._kv_capacity else None
        batch = plan_batch(self._running.values(), self._waiting.values(), self._token_budget,
                           available_blocks=available, prefill_chunk_size=self._prefill_chunk_size,
                           checkpoint_interval=self._checkpoint_interval, prepare_prefill=self._prepare_prefill)
        if not batch:
            return []
        sampled = dict(self._runner.execute(batch))
        expected = {item.request_id for item in batch if item.sample}
        if sampled.keys() != expected:
            raise ValueError("runner returned token IDs for an unexpected set of requests")
        events = []
        for item in batch:
            request = self._running.get(item.request_id)
            if request is None:
                request = self._waiting.pop(item.request_id)
                self._running[item.request_id] = request
                self._claimed_blocks += request.kv_claim
            request.computed = item.position + len(item.token_ids)
            if item.sample:
                token = sampled[item.request_id]
                request.last_token = token
                request.generated += 1
                finished = request.generated == request.max_new_tokens or token in self._eos_ids
                events.append(TokenEvent(item.request_id, token, finished))
                if finished:
                    self._remove_request(item.request_id)
                    continue
            request.service_order = next(self._service_order)
            self._running.move_to_end(item.request_id)
        return events
