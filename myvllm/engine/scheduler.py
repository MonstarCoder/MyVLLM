"""Build a mixed prefill/decode batch within a per-step token budget."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from heapq import merge
from operator import attrgetter

from myvllm.engine.ngram import NgramHistory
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
    history: NgramHistory | None = None
    uses_mtp: bool = False
    uses_dflash: bool = False


@dataclass(frozen=True)
class BatchItem:
    request_id: int
    phase: Phase
    position: int
    token_ids: tuple[int, ...]
    sample: bool
    sampling_params: SamplingParams = SamplingParams()
    eos_ids: frozenset[int] = frozenset()
    verifies_draft: bool = False
    uses_mtp: bool = False
    mtp_limit: int = 0
    next_prompt_token: int | None = None
    remaining: int = 0
    uses_dflash: bool = False
    dflash_limit: int = 0

    @property
    def draft_limit(self) -> int:
        return self.mtp_limit or self.dflash_limit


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
               prepare_mtp_prefill: Callable[[int, tuple[int, ...]], int] | None = None,
               available_blocks: int | None = None, draft_tokens: int = 0,
               eos_ids: frozenset[int] = frozenset(), kv_capacity: KVCapacity | None = None) -> tuple[BatchItem, ...]:
    """Merge active turns with the admissible FIFO prefix in service order."""
    batch: list[BatchItem] = []
    requests = merge(running, _admissible(waiting, available_blocks), key=attrgetter("service_order"))
    for request in requests:
        phase = Phase.PREFILL if request.computed < len(request.prompt) else Phase.DECODE
        start = request.computed
        limit = 0
        remaining = request.max_new_tokens - request.generated
        uses_mtp = request.uses_mtp and remaining > 1
        uses_dflash = request.uses_dflash and remaining > 1
        learned_draft = uses_mtp or uses_dflash
        next_prompt_token = None
        if phase == Phase.PREFILL:
            if start == 0 and prepare_prefill is not None and not uses_dflash:
                prepare = prepare_mtp_prefill if uses_mtp else prepare_prefill
                start = prepare(request.request_id, request.prompt)
            length = token_budget if prefill_chunk_size is None else min(token_budget, prefill_chunk_size)
            end = start + length
            if checkpoint_interval and not uses_dflash:
                boundary = (start // checkpoint_interval + 1) * checkpoint_interval
                end = min(end, boundary)
            tokens = request.prompt[start:end]
            sample = start + len(tokens) == len(request.prompt)
            if uses_mtp and not sample:
                next_prompt_token = request.prompt[start + len(tokens)]
        else:
            assert request.last_token is not None
            tokens = (request.last_token,)
            if request.history is not None or learned_draft:
                limit = min(draft_tokens, token_budget - 1, remaining - 1)
                if kv_capacity is not None:
                    limit = min(limit, kv_capacity.num_blocks * kv_capacity.block_size - start - 1)
                limit = max(0, limit)
                if request.history is not None:
                    tokens += request.history.propose(limit)
            sample = True
        batch.append(BatchItem(request.request_id, phase, start, tokens, sample, request.sampling_params,
                               eos_ids=eos_ids, verifies_draft=phase is Phase.DECODE and len(tokens) > 1,
                               uses_mtp=uses_mtp, mtp_limit=limit if uses_mtp else 0,
                               uses_dflash=uses_dflash, dflash_limit=limit if uses_dflash else 0,
                               next_prompt_token=next_prompt_token, remaining=remaining if learned_draft else 0))
        token_budget -= len(tokens) + (limit if learned_draft else 0)
        if token_budget == 0:
            break
    return tuple(batch)
