"""Build a single-phase batch within a per-step token budget."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum

from myvllm.sampling.params import SamplingParams


class Phase(Enum):
    PREFILL = "prefill"
    DECODE = "decode"


@dataclass
class Request:
    request_id: int
    prompt: tuple[int, ...]
    max_new_tokens: int
    computed: int = 0
    generated: int = 0
    last_token: int | None = None
    sampling_params: SamplingParams = SamplingParams()


@dataclass(frozen=True)
class BatchItem:
    request_id: int
    phase: Phase
    position: int
    token_ids: tuple[int, ...]
    sample: bool
    sampling_params: SamplingParams = SamplingParams()


def plan_batch(requests: Iterable[Request], token_budget: int, *, checkpoint_interval: int = 0,
               prepare_prefill: Callable[[int, tuple[int, ...]], int] | None = None) -> tuple[BatchItem, ...]:
    """Follow admission order and use the oldest request to choose the phase."""
    batch: list[BatchItem] = []
    for request in requests:
        phase = Phase.PREFILL if request.computed < len(request.prompt) else Phase.DECODE
        if batch and phase != batch[0].phase:
            continue
        start = request.computed
        if phase == Phase.PREFILL:
            if start == 0 and prepare_prefill is not None:
                start = prepare_prefill(request.request_id, request.prompt)
            end = start + token_budget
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
