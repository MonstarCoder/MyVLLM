"""Reusable per-request destinations for Gated DeltaNet state updates."""
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class DeltaState:
    history: Tensor
    memory: Tensor


# Layer indices match QwenText.layers. Full attention entries stay empty.
GDNSlot = list[DeltaState | None]


class GDNStatePool:
    def __init__(self, num_layers: int):
        self._num_layers = num_layers
        self._active: dict[int, GDNSlot] = {}
        self._free: list[GDNSlot] = []

    @contextmanager
    def reserve(self, request_id: int) -> Iterator[GDNSlot]:
        """Write the next state into a spare slot while the old one remains readable."""
        dest = self._free.pop() if self._free else [None] * self._num_layers
        try:
            yield dest
        except BaseException:
            self._free.append(dest)
            raise
        else:
            self.release(request_id)
            self._active[request_id] = dest

    def release(self, request_id: int) -> None:
        slot = self._active.pop(request_id, None)
        if slot is not None:
            self._free.append(slot)
