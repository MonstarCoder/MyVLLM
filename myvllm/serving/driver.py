"""Own one Engine and route its token events to asynchronous clients."""
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from myvllm.sampling.params import SamplingParams


@dataclass(eq=False)
class Ticket:
    tokens: list[int]
    limit: int
    params: SamplingParams
    events: asyncio.Queue = field(default_factory=asyncio.Queue)
    request_id: int | None = None


class EngineDriver:
    def __init__(self, engine):
        self.engine = engine
        self.pending = {}
        self.active = {}
        self.cancelled = set()
        self.wakeup = asyncio.Event()
        self.closing = False

    def submit(self, tokens, limit, params):
        if self.closing:
            raise RuntimeError("generation service is shutting down")
        ticket = Ticket(tokens, limit, params)
        self.pending[ticket] = None
        self.wakeup.set()
        return ticket

    def discard(self, ticket):
        self.pending.pop(ticket, None)
        if ticket.request_id in self.active:
            self.cancelled.add(ticket.request_id)

    async def run(self):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="myvllm-engine") as worker:
            await self._run_batches(worker)

    async def _run_batches(self, worker):
        loop = asyncio.get_running_loop()
        while not self.closing:
            for key in self.cancelled:
                self.engine.cancel_request(key)
                self.active.pop(key, None)
            self.cancelled.clear()
            for ticket in self.pending:
                key = self.engine.add_request(ticket.tokens, max_new_tokens=ticket.limit, sampling_params=ticket.params)
                ticket.request_id = key
                self.active[key] = ticket
            self.pending.clear()
            if not self.active:
                self.wakeup.clear()
                await self.wakeup.wait()
                continue
            try:
                events = await loop.run_in_executor(worker, self.engine.step)
            except Exception:
                logging.exception("Engine step failed")
                for key, ticket in self.active.items():
                    self.engine.cancel_request(key)
                    ticket.events.put_nowait(RuntimeError("generation step failed"))
                self.active.clear()
                continue
            for event in events:
                ticket = self.active[event.request_id]
                if event.request_id not in self.cancelled:
                    ticket.events.put_nowait(event)
                if event.finished:
                    del self.active[event.request_id]
        for key, ticket in self.active.items():
            self.engine.cancel_request(key)
            ticket.events.put_nowait(RuntimeError("generation service closed"))
        for ticket in self.pending:
            ticket.events.put_nowait(RuntimeError("generation service closed"))
        self.active.clear()
        self.pending.clear()

    def stop(self):
        self.closing = True
        self.wakeup.set()
