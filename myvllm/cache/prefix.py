"""Block-hash lookup for full KV blocks and matching immutable model state."""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from struct import pack

from .block_pool import BlockPool
from .gdn_pool import GDNStatePool
from .paged_kv import PagedKVCache


@dataclass
class _BlockChain:
    parent: "_BlockChain | None"
    suffix: tuple[int, ...]
    length: int  # Number of physical block IDs in the chain.
    owners: int = 1

    def materialize(self) -> tuple[int, ...]:
        segments = []
        node = self
        while node is not None:
            segments.append(node.suffix)
            node = node.parent
        return tuple(block for suffix in reversed(segments) for block in suffix)

    def drop(self, pool: BlockPool) -> None:
        node = self
        while node is not None:
            node.owners -= 1
            if node.owners:
                break
            pool.drop(node.suffix)
            node = node.parent


@dataclass
class _Checkpoint:
    chain: _BlockChain
    state: object
    mtp_next: int | None = None


@dataclass
class _Prompt:
    keys: list[bytes]
    start: int
    precision: str
    chain: _BlockChain | None = None


class PrefixCache:
    def __init__(self, kv: PagedKVCache, gdn: GDNStatePool | None, block_size: int,
                 interval: int, capacity: int):
        self.kv = kv
        self.gdn = gdn
        self.block_size = block_size
        self.interval = interval
        self.capacity = capacity
        self._entries: OrderedDict[bytes, _Checkpoint] = OrderedDict()
        self._prompts: dict[int, _Prompt] = {}

    def prepare(self, request_id: int, tokens: tuple[int, ...], precision: str, *, mtp: bool = False) -> tuple[int, object | None]:
        previous = self._prompts.get(request_id)
        if previous is not None:
            # A failed first batch can re-enter admission before host progress commits.
            if previous.precision == precision:
                return previous.start, None
            self.kv.release(request_id)
            if self.gdn is not None:
                self.gdn.release(request_id)
            self.release(request_id)

        keys = []
        digest = precision.encode()
        for end in range(self.block_size, len(tokens) + 1, self.block_size):
            block = tokens[end - self.block_size:end]
            digest = sha256(digest + pack(f"<{self.block_size}q", *block)).digest()
            if end % self.interval == 0:
                keys.append(digest)
        # One prompt token must run to produce the first logits.
        count = (len(tokens) - 1) // self.interval
        for index in range(count - 1, -1, -1):
            key = keys[index]
            entry = self._entries.get(key)
            start = (index + 1) * self.interval
            if entry is not None and (not mtp or tokens[start] == entry.mtp_next):
                plan = _Prompt(keys, start, precision, entry.chain)
                self._prompts[request_id] = plan
                entry.chain.owners += 1
                try:
                    self.kv.attach(request_id, entry.chain.materialize())
                    try:
                        if self.gdn is not None:
                            self.gdn.attach(request_id, entry.state)
                    except BaseException:
                        self.kv.release(request_id)
                        raise
                except BaseException:
                    self.release(request_id)
                    raise
                self._entries.move_to_end(key)
                return start, entry.state
        self._prompts[request_id] = _Prompt(keys, 0, precision)
        return 0, None

    def evict_oldest(self) -> bool:
        if not self._entries:
            return False
        _, entry = self._entries.popitem(last=False)
        entry.chain.drop(self.kv.pool)
        if self.gdn is not None:
            self.gdn.drop(entry.state)
        return True

    def make_room(self, position: int, count: int) -> None:
        size = self.block_size
        needed = (position + count + size - 1) // size - (position + size - 1) // size
        while self._entries and self.kv.pool.num_free_blocks < needed:
            self.evict_oldest()

    def commit(self, request_id: int, end: int, final: bool, precision: str,
               mtp_next: int | None = None, *, snapshot=None) -> None:
        prompt = self._prompts.get(request_id)
        if prompt is None:
            return
        if precision != prompt.precision:
            # A mixed-precision history cannot be keyed as a uniform-precision prefix.
            self.release(request_id)
            return
        if end % self.interval == 0:
            key = prompt.keys[end // self.interval - 1]
            try:
                self._store(request_id, key, prompt, mtp_next, snapshot)
            except MemoryError:
                # Forward already committed. A failed optional cache insertion
                # must not force the engine to retry a successful step.
                self.release(request_id)
                return
        if final:
            self.release(request_id)

    def _store(self, request_id: int, key: bytes, prompt: _Prompt, mtp_next, snapshot) -> None:
        previous = self._entries.get(key)
        if previous is not None and (previous.mtp_next is not None or mtp_next is None):
            self._entries.move_to_end(key)
            return
        parent = prompt.chain
        suffix = self.kv.pool.block_table(request_id, parent.length if parent else 0)
        total = len(suffix) + (parent.length if parent else 0)
        chain = _BlockChain(parent, suffix, total)
        self.kv.pool.retain(suffix)
        try:
            # GDN pool slots need explicit pins. Qwen4 snapshots own their
            # state via tensor references and die with the checkpoint.
            state = self.gdn.pin(request_id) if self.gdn is not None else snapshot
            if state is None:
                raise ValueError("prefix checkpoint requires a model state")
            try:
                self._entries[key] = _Checkpoint(chain, state, mtp_next)
            except BaseException:
                if self.gdn is not None:
                    self.gdn.drop(state)
                raise
        except BaseException:
            self.kv.pool.drop(suffix)
            raise
        # Transfer the prompt's previous owner to the child's parent link.
        # The new segment is owned by the prompt and the published checkpoint.
        chain.owners += 1
        prompt.chain = chain
        if previous is not None:
            # A target-only checkpoint can now also serve MTP requests. Live
            # readers and descendants retain their own references to its pages.
            previous.chain.drop(self.kv.pool)
            if self.gdn is not None:
                self.gdn.drop(previous.state)
            self._entries.move_to_end(key)
        if len(self._entries) > self.capacity:
            self.evict_oldest()

    def release(self, request_id: int) -> None:
        prompt = self._prompts.pop(request_id, None)
        if prompt is not None and prompt.chain is not None:
            prompt.chain.drop(self.kv.pool)
