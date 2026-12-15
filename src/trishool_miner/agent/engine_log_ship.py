"""Sends the guarded engine log to the platform as `engine_log` messages, always (Brewhall #97).

The supervisor already guarded every line (engine/engine_log.py); this only reads its spool and
sends it in order, in batches, holding what the line could not take. Never filtered to a window.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from trishool_miner.agent.engine.engine_log import SpoolReader
from trishool_miner.agent.interfaces import LineDownError
from trishool_miner.agent.logs import log_event
from trishool_miner.protocol.messages import MAX_ENGINE_LOG_LINES, engine_log_line

log = logging.getLogger(__name__)

SHIP_EVERY_S = 2.0
BATCH_BYTES = 64 * 1024
HELD_MAX = 20_000  # records waiting for the line; the oldest go first past this

Send = Callable[[str, dict[str, Any]], Awaitable[None]]


class EngineLogShipper:
    def __init__(
        self,
        control_dir: Path,
        send: Send,
        is_up: Callable[[], bool],
        every_s: float = SHIP_EVERY_S,
    ) -> None:
        self.reader = SpoolReader(control_dir)
        self._send, self._is_up, self._every_s = send, is_up, every_s
        self.held: deque[dict[str, Any]] = deque(maxlen=HELD_MAX)

    async def run(self) -> None:
        while True:
            await self.ship_once()
            await asyncio.sleep(self._every_s)

    async def ship_once(self) -> None:
        """Read what is new, then send while the line is up; on a dropped line keep the rest."""
        self.held.extend(await asyncio.to_thread(self.reader.read))
        while self.held and self._is_up():
            batch = self._next_batch()
            try:
                await self._send(
                    "engine_log",
                    {
                        "run": batch[0]["run"],
                        "seq": batch[0]["seq"],
                        "lines": [engine_log_line(r["ts"], r["line"]) for r in batch],
                    },
                )
            except LineDownError:
                log_event(log, "engine_log_held", count=len(self.held))
                return
            for _ in batch:
                self.held.popleft()

    def _next_batch(self) -> list[dict[str, Any]]:
        """Consecutive records of one run with consecutive seqs (the message names the first),
        at most MAX_ENGINE_LOG_LINES and about BATCH_BYTES."""
        batch = [self.held[0]]
        size = len(self.held[0]["line"])
        for record in list(self.held)[1:MAX_ENGINE_LOG_LINES]:
            last = batch[-1]
            size += len(record["line"])
            if record["run"] != last["run"] or record["seq"] != last["seq"] + 1:
                break
            if size > BATCH_BYTES:
                break
            batch.append(record)
        return batch
