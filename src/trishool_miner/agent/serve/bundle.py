"""Chunk bundling for one answer: the first event goes out at once (time to first token is
never delayed), after that at most one chunk per interval carrying every event since the last.
Events are whole `data: ...\\n\\n` texts and are never split."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

from trishool_miner.agent.interfaces import LineDownError

SendChunk = Callable[[int, str], Awaitable[None]]

CHUNK_INTERVAL_S = 0.05


class ChunkBundler:
    def __init__(
        self,
        send_chunk: SendChunk,
        on_line_down: Callable[[], None],
        interval_s: float = CHUNK_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._send_chunk = send_chunk
        self._on_line_down = on_line_down
        self._interval_s = interval_s
        self._clock = clock
        self._sleep = sleep
        self._pending: list[str] = []
        self._index = 0
        self._last_sent = 0.0
        self._lock = asyncio.Lock()
        self._timer: asyncio.Task[None] | None = None

    async def add(self, event: str) -> None:
        self._pending.append(event)
        if self._index == 0:
            await self._flush()
            return
        wait = self._interval_s - (self._clock() - self._last_sent)
        if wait <= 0:
            await self._flush()
        elif self._timer is None:
            self._timer = asyncio.create_task(self._flush_later(wait))

    async def close(self) -> None:
        """Send whatever is left, as one last chunk."""
        self._stop_timer()
        await self._flush()

    def discard(self) -> None:
        """Drop what is left (a cancelled answer sends nothing more)."""
        self._stop_timer()
        self._pending.clear()

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    async def _flush_later(self, wait: float) -> None:
        await self._sleep(wait)
        self._timer = None
        # shielded: a close() that cancels this timer must not cut a chunk off mid-send
        try:
            await asyncio.shield(self._flush())
        except LineDownError:  # nobody awaits the timer, so the owner is told instead
            self._on_line_down()

    async def _flush(self) -> None:
        async with self._lock:
            if not self._pending:
                return
            data, self._pending = "".join(self._pending), []
            index = self._index
            self._index += 1
            self._last_sent = self._clock()
            await self._send_chunk(index, data)
