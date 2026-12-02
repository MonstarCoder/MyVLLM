"""Paged attention with persistent physical buffers and incremental block tables."""
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import os
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from myvllm.cache.block_pool import BlockPool

if TYPE_CHECKING:
    from myvllm.models.qwen_text import LayerState, QwenText


def _cache_layers(model):
    yield from model.layers
    if hasattr(model, "mtp"):
        yield from model.mtp.layers


def cache_block_count(model: "QwenText", block_size: int, token_limit: int | None, *,
                      draft_bytes_per_token: int = 0) -> int:
    """Bound auto capacity by free memory and the caller's working set."""
    bytes_per_token = 0
    for layer in _cache_layers(model):
        if layer.layer_type == "full_attention":
            for proj in (layer.self_attn.k_proj, layer.self_attn.v_proj):
                bytes_per_token += proj.out_features * proj.weight.element_size()
    device = model.embed_tokens.weight.device
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        budget = max(0, free - total // 10)
    else:
        # The offline CLI knows the maximum number of input positions.
        # Keep the general-purpose CPU runner bounded even on large hosts.
        try:
            available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            available = 512 << 20
        budget = available // 2
        if token_limit is None:
            budget = min(budget, 256 << 20)
    if bytes_per_token == 0:
        raise ValueError("paged KV requires at least one full attention layer")
    capacity = budget // ((bytes_per_token + draft_bytes_per_token) * block_size)
    if token_limit is not None:
        capacity = min(capacity, (token_limit + block_size - 1) // block_size)
    if capacity < 1:
        raise MemoryError("auto KV budget cannot hold one block")
    return capacity


@dataclass(frozen=True)
class CPUPageView:
    keys: Tensor
    values: Tensor
    # Tuples are (physical start slot, token count), in logical order.
    prefix: tuple[tuple[int, int], ...]
    writes: tuple[tuple[int, int], ...]

    def span(self, offset: int, length: int):
        prefix = list(self.prefix)
        writes = []
        for slot, count in self.writes:
            before = min(offset, count)
            if before:
                prefix.append((slot, before))
                offset -= before
            take = min(length, count - before)
            if take:
                writes.append((slot + before, take))
                length -= take
            if not length:
                break
        return CPUPageView(self.keys, self.values, tuple(prefix), tuple(writes))

    def store(self, k: Tensor, v: Tensor):
        if k.dtype != self.keys.dtype and torch.promote_types(k.dtype, self.keys.dtype) != self.keys.dtype:
            raise ValueError(f"cannot store {k.dtype} KV losslessly in a {self.keys.dtype} pool")
        start = 0
        for slot, count in self.writes:
            self.keys.narrow(0, slot, count).copy_(k.narrow(0, start, count))
            self.values.narrow(0, slot, count).copy_(v.narrow(0, start, count))
            start += count

    def attend(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        length, heads, dim = q.shape
        kv_heads = k.size(1)
        self.store(k, v)

        # Express GQA as a stride-zero view along the query-group dimension.
        groups = heads // kv_heads
        query = q.transpose(0, 1).reshape(kv_heads, groups, length, dim)

        rows = None

        def attend_span(keys: Tensor, values: Tensor, causal: bool):
            nonlocal rows
            keys = keys.to(q.dtype)[:, None]
            values = values.to(q.dtype)[:, None]
            flash = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu
            if not causal:
                # All queries see this whole span. Fold GQA groups into the
                # query rows so the kernel reads each KV head only once.
                if rows is None:
                    rows = query.reshape(kv_heads, 1, groups * length, dim)
                out, lse = flash(rows, keys, values)
                return out.reshape_as(query), lse.reshape(kv_heads, groups, length)
            return flash(query, keys.expand(-1, groups, -1, -1),
                         values.expand(-1, groups, -1, -1), is_causal=True)

        # Prefill reads the projections directly. For decode, adjacent old
        # and new slots form a single view, hence a single attention call.
        prefix = self.prefix
        if length == 1 and prefix and prefix[-1][0] + prefix[-1][1] == self.writes[0][0]:
            slot, count = prefix[-1]
            output, lse = attend_span(self.keys.narrow(0, slot, count + 1).transpose(0, 1),
                                      self.values.narrow(0, slot, count + 1).transpose(0, 1), False)
            prefix = prefix[:-1]
        else:
            output, lse = attend_span(k.transpose(0, 1), v.transpose(0, 1), length > 1)
        if prefix:
            output = output.float()
            for slot, count in prefix:
                part, part_lse = attend_span(self.keys.narrow(0, slot, count).transpose(0, 1),
                                            self.values.narrow(0, slot, count).transpose(0, 1), False)
                lse = torch.logaddexp(lse, part_lse)
                output = torch.lerp(output, part.float(), (part_lse - lse).exp().unsqueeze(-1))
        return output.to(q.dtype).reshape(heads, length, dim).transpose(0, 1)


@dataclass(frozen=True)
class CUDAPageView:
    keys: Tensor
    values: Tensor
    table: Tensor
    length: Tensor
    kernel: Callable[..., Tensor]

    def span(self, offset: int, length: int):
        if offset == 0:
            return self
        return CUDAPageView(self.keys, self.values, self.table, self.length + offset, self.kernel)

    def store(self, k: Tensor, v: Tensor):
        positions = self.length + torch.arange(len(k), device=k.device)
        size = self.keys.shape[1]
        pages = self.table[0, positions // size].long()
        slots = positions % size
        self.keys[pages, slots] = k
        self.values[pages, slots] = v

    def attend(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        # The same kernel appends the new K/V and attends using the page table.
        return self.kernel(q[None], self.keys, self.values, k=k[None], v=v[None],
                           cache_seqlens=self.length, block_table=self.table, causal=True)[0]


def cuda_paged_kernel(block_size: int) -> Callable[..., Tensor]:
    if block_size % 256:
        raise ValueError("FlashAttention-2 paged KV requires block_size divisible by 256")
    try:
        from flash_attn import flash_attn_with_kvcache
    except ImportError as exc:
        raise ImportError("CUDA paged attention requires FlashAttention-2 (flash-attn 2.x)") from exc
    return flash_attn_with_kvcache


class PagedKVCache:
    def __init__(self, model: "QwenText", *, num_blocks: int, block_size: int):
        self.pool = BlockPool(num_blocks=num_blocks, block_size=block_size)
        self._size = block_size
        self._capacity = num_blocks
        self._device = model.embed_tokens.weight.device
        self._num_layers = len(model.layers)
        self._cpu_runs: dict[int, list[tuple[int, int]]] = {}
        self._gpu_tables: dict[int, Tensor] = {}
        self._kernel = None
        if self._device.type == "cuda":
            if model.embed_tokens.weight.dtype not in (torch.float16, torch.bfloat16):
                raise ValueError("CUDA paged attention requires BF16 or FP16 weights")
            self._kernel = cuda_paged_kernel(block_size)
        self._buffers = {}
        for index, layer in enumerate(_cache_layers(model)):
            if layer.layer_type == "full_attention":
                attention = layer.self_attn
                heads = attention.k_proj.out_features // attention.head_dim
                shape = (num_blocks, block_size, heads, attention.head_dim)
                if self._device.type == "cpu":
                    shape = (num_blocks * block_size, heads, attention.head_dim)
                self._buffers[index] = (attention.k_proj.weight.new_empty(shape),
                                        attention.v_proj.weight.new_empty(shape))

    def _cuda_table(self, request_id: int, end: int, new: tuple[int, ...]) -> Tensor:
        used = (end + self._size - 1) // self._size
        old_count = used - len(new)
        table = self._gpu_tables.get(request_id)
        if table is None or table.numel() < used:
            capacity = min(self._capacity, 1 << (used - 1).bit_length())
            bigger = torch.empty(capacity, device=self._device, dtype=torch.int32)
            if old_count:
                bigger[:old_count].copy_(table[:old_count])
            self._gpu_tables[request_id] = table = bigger
        if new:
            table[old_count:used].copy_(torch.tensor(new, dtype=torch.int32), non_blocking=True)
        return table[:used].unsqueeze(0)

    def _append_runs(self, runs: list[tuple[int, int]], new: tuple[int, ...], position: int):
        # Each entry marks the start of a physically contiguous run in logical order.
        logical = (position + self._size - 1) // self._size * self._size
        for block in new:
            physical = block * self._size
            if not runs or physical != runs[-1][1] + logical - runs[-1][0]:
                runs.append((logical, physical))
            logical += self._size

    def _cpu_spans(self, runs: list[tuple[int, int]], new: tuple[int, ...], position: int, end: int):
        self._append_runs(runs, new, position)
        prefix, writes = [], []
        for index, (begin, slot) in enumerate(runs):
            stop = runs[index + 1][0] if index + 1 < len(runs) else end
            if begin < position:
                prefix.append((slot, min(stop, position) - begin))
            if stop > position:
                first = max(begin, position)
                writes.append((slot + first - begin, stop - first))
        return tuple(prefix), tuple(writes)

    @contextmanager
    def reserve(self, request_id: int, position: int, num_tokens: int,
                states: tuple["LayerState", ...], *, mtp: bool = False) -> Iterator[tuple["LayerState", ...]]:
        end = position + num_tokens
        with self.pool.reserve_blocks(request_id, position=position, num_tokens=num_tokens) as new:
            inputs = list(states) if states else [None] * self._num_layers
            if mtp:
                inputs.append(None)
            runs = None
            try:
                if self._kernel is not None:
                    table = self._cuda_table(request_id, end, new)
                    length = torch.full((1,), position, device=self._device, dtype=torch.int32)
                    for i, buffers in self._buffers.items():
                        if i == self._num_layers and not mtp:
                            continue
                        inputs[i] = CUDAPageView(*buffers, table, length, self._kernel)
                else:
                    runs = self._cpu_runs.setdefault(request_id, [])
                    mark = len(runs)
                    prefix, writes = self._cpu_spans(runs, new, position, end)
                    for i, buffers in self._buffers.items():
                        if i == self._num_layers and not mtp:
                            continue
                        inputs[i] = CPUPageView(*buffers, prefix, writes)
                yield tuple(inputs)
            except BaseException:
                if runs is not None:
                    del runs[mark:]
                if position == 0:
                    self._cpu_runs.pop(request_id, None)
                    self._gpu_tables.pop(request_id, None)
                raise

    def trim(self, request_id: int, length: int) -> None:
        self.pool.trim(request_id, length)
        runs = self._cpu_runs.get(request_id)
        if runs:
            while runs and runs[-1][0] >= length:
                runs.pop()
        # CUDA reservations slice the device table to its current logical size;
        # the next append overwrites any stale entries in its unused capacity.

    def attach(self, request_id: int, blocks: tuple[int, ...]) -> None:
        """Restore addressing once; all subsequent reserves append private slots."""
        self.pool.attach(request_id, blocks)
        try:
            if self._kernel is not None:
                self._cuda_table(request_id, len(blocks) * self._size, blocks)
            else:
                runs = []
                self._append_runs(runs, blocks, 0)
                self._cpu_runs[request_id] = runs
        except BaseException:
            self.release(request_id)
            raise

    def release(self, request_id: int) -> None:
        self.pool.release(request_id)
        self._cpu_runs.pop(request_id, None)
        self._gpu_tables.pop(request_id, None)
