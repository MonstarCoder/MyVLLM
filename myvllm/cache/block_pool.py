"""Per-request addressing for a fixed pool of KV blocks."""

from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import islice


@dataclass
class _BlockTable:
    blocks: list[int] = field(default_factory=list)
    length: int = 0


def _slot(blocks: Sequence[int], position: int, block_size: int) -> int:
    logical_block, offset = divmod(position, block_size)
    return blocks[logical_block] * block_size + offset


class BlockPool:
    """Allocate and reference-count KV blocks for requests in a synchronous execution loop."""

    def __init__(self, *, num_blocks: int, block_size: int):
        if type(num_blocks) is not int or num_blocks <= 0:
            raise ValueError("num_blocks must be a positive integer")
        if type(block_size) is not int or block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        self._block_size = block_size
        self._free = deque(range(num_blocks))
        self._capacity = num_blocks
        self._extra_refs: list[int] | None = None
        self._tables: dict[int, _BlockTable] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    def append(self, request_id: int, *, position: int, num_tokens: int) -> tuple[int, ...]:
        """Reserve a contiguous logical range and return its physical slot IDs."""
        with self.reserve(request_id, position=position, num_tokens=num_tokens) as slots:
            return slots

    @contextmanager
    def reserve(self, request_id: int, *, position: int, num_tokens: int) -> Iterator[tuple[int, ...]]:
        """Expose individual slot IDs to callers that need a slot mapping."""
        with self.reserve_blocks(request_id, position=position, num_tokens=num_tokens):
            blocks = self._tables[request_id].blocks
            yield tuple(_slot(blocks, i, self._block_size)
                        for i in range(position, position + num_tokens))

    @contextmanager
    def reserve_blocks(self, request_id: int, *, position: int, num_tokens: int) -> Iterator[tuple[int, ...]]:
        """Yield only new physical block IDs; restore the original table on failure."""
        if type(position) is not int or position < 0:
            raise ValueError("position must be a non-negative integer")
        if type(num_tokens) is not int or num_tokens <= 0:
            raise ValueError("num_tokens must be a positive integer")
        table = self._tables.get(request_id)
        if table is None:
            table = _BlockTable()
        if position != table.length:
            raise ValueError(f"expected position {table.length}, got {position}")

        end = position + num_tokens
        total_blocks = (end + self._block_size - 1) // self._block_size
        needed = total_blocks - len(table.blocks)
        if needed > len(self._free):
            raise MemoryError(f"need {needed} additional KV blocks, have {len(self._free)}")

        new_blocks = tuple(islice(self._free, needed))
        table.blocks.extend(new_blocks)
        self._tables[request_id] = table
        table.length = end
        for _ in new_blocks:
            self._free.popleft()
        try:
            yield new_blocks
        except BaseException:
            table = self._tables[request_id]
            keep = (position + self._block_size - 1) // self._block_size
            while len(table.blocks) > keep:
                self._free.appendleft(table.blocks.pop())
            table.length = position
            if position == 0:
                del self._tables[request_id]
            raise

    def trim(self, request_id: int, length: int) -> None:
        """Discard the unconfirmed suffix of a live speculative reservation."""
        table = self._tables[request_id]
        if not 0 < length <= table.length:
            raise ValueError("invalid committed KV length")
        keep = (length + self._block_size - 1) // self._block_size
        self.drop(table.blocks[keep:])
        del table.blocks[keep:]
        table.length = length

    def block_table(self, request_id: int, start_block: int = 0) -> tuple[int, ...]:
        """Return a snapshot in logical block order."""
        blocks = self._tables[request_id].blocks
        return tuple(blocks[start_block:]) if start_block else tuple(blocks)

    def slot_at(self, request_id: int, position: int) -> int:
        """Look up a reserved logical position, including positions from earlier chunks."""
        table = self._tables[request_id]
        if type(position) is not int or not 0 <= position < table.length:
            raise IndexError("position is outside the reserved token range")
        return _slot(table.blocks, position, self._block_size)

    def retain(self, blocks: Sequence[int]) -> None:
        if self._extra_refs is None:
            self._extra_refs = [0] * self._capacity
        for index, block in enumerate(blocks):
            try:
                self._extra_refs[block] += 1
            except BaseException:
                for held in range(index):
                    self._extra_refs[blocks[held]] -= 1
                raise

    def drop(self, blocks: Sequence[int]) -> None:
        if self._extra_refs is None:
            self._free.extend(blocks)
            return
        for block in blocks:
            if self._extra_refs[block]:
                self._extra_refs[block] -= 1
            else:
                self._free.append(block)

    def attach(self, request_id: int, blocks: tuple[int, ...]) -> None:
        if request_id in self._tables:
            raise ValueError("request already owns a block table")
        table = _BlockTable(list(blocks), len(blocks) * self._block_size)
        self.retain(blocks)
        try:
            self._tables[request_id] = table
        except BaseException:
            self.drop(blocks)
            raise

    def release(self, request_id: int) -> None:
        table = self._tables.pop(request_id, None)
        if table is not None:
            self.drop(table.blocks)
