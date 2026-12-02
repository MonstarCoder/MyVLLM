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
        self._pins: dict[int, int] = {}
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

    def pin(self, request_id: int) -> GDNSlot:
        slot = self._active[request_id]
        self._pins[id(slot)] = self._pins.get(id(slot), 0) + 1
        return slot

    def attach(self, request_id: int, slot: GDNSlot) -> None:
        if request_id in self._active:
            raise ValueError("request already owns GDN state")
        self._pins[id(slot)] = self._pins.get(id(slot), 0) + 1
        try:
            self._active[request_id] = slot
        except BaseException:
            self.drop(slot)
            raise

    def drop(self, slot: GDNSlot) -> None:
        # Pins count additional owners beyond the first. All owners drop alike.
        count = self._pins.get(id(slot), 0)
        if count == 0:
            self._free.append(slot)
        elif count == 1:
            del self._pins[id(slot)]
        else:
            self._pins[id(slot)] = count - 1

    def discard_idle(self) -> None:
        """Return idle tensor storage to the device allocator after an OOM."""
        self._free.clear()

    def release(self, request_id: int) -> None:
        slot = self._active.pop(request_id, None)
        if slot is not None:
            self.drop(slot)
