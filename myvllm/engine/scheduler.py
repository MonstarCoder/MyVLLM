"""Build a mixed prefill/decode batch within a per-step token budget."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from heapq import merge
from operator import attrgetter

from myvllm.sampling.params import SamplingParams


class Phase(Enum):
    PREFILL = "prefill"
    DECODE = "decode"


@dataclass(frozen=True)
class KVCapacity:
    num_blocks: int
    block_size: int

    def claim(self, positions: int) -> int:
        # An oversized request may still terminate early at EOS. Run it alone.
        return min(self.num_blocks, (positions + self.block_size - 1) // self.block_size)


@dataclass
class Request:
    request_id: int
    prompt: tuple[int, ...]
    max_new_tokens: int
    computed: int = 0
    generated: int = 0
    last_token: int | None = None
    sampling_params: SamplingParams = SamplingParams()
    kv_claim: int = 0
    service_order: int = 0


@dataclass(frozen=True)
class BatchItem:
    request_id: int
    phase: Phase
    position: int
    token_ids: tuple[int, ...]
    sample: bool
    sampling_params: SamplingParams = SamplingParams()


def _admissible(waiting: Iterable[Request], available_blocks: int | None) -> Iterable[Request]:
    for request in waiting:
        if available_blocks is not None:
            if request.kv_claim > available_blocks:
                return
            available_blocks -= request.kv_claim
        yield request


def plan_batch(running: Iterable[Request], waiting: Iterable[Request], token_budget: int, *,
               prefill_chunk_size: int | None = None, checkpoint_interval: int = 0,
               prepare_prefill: Callable[[int, tuple[int, ...]], int] | None = None,
               available_blocks: int | None = None) -> tuple[BatchItem, ...]:
    """Merge active turns with the admissible FIFO prefix in service order."""
    batch: list[BatchItem] = []
    requests = merge(running, _admissible(waiting, available_blocks), key=attrgetter("service_order"))
    for request in requests:
        phase = Phase.PREFILL if request.computed < len(request.prompt) else Phase.DECODE
        start = request.computed
        if phase == Phase.PREFILL:
            if start == 0 and prepare_prefill is not None:
                start = prepare_prefill(request.request_id, request.prompt)
            length = token_budget if prefill_chunk_size is None else min(token_budget, prefill_chunk_size)
            end = start + length
            if checkpoint_interval:
                boundary = (start // checkpoint_interval + 1) * checkpoint_interval
                end = min(end, boundary)
            tokens = request.prompt[start:end]
            sample = start + len(tokens) == len(request.prompt)
        else:
            assert request.last_token is not None
            tokens = (request.last_token,)
            sample = True
        batch.append(BatchItem(request.request_id, phase, start, tokens, sample, request.sampling_params))
        token_budget -= len(tokens)
        if token_budget == 0:
            break
    return tuple(batch)
