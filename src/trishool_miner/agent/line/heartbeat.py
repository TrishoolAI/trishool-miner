"""Heartbeat task: one `heartbeat {in_flight}` every `heartbeat_s` (set by `admitted`); every
Nth beat also a `status` whose detail carries the GPU health."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from trishool_miner.agent.attest.gpu import gpu_health
from trishool_miner.agent.interfaces import LineDownError, SendFn
from trishool_miner.agent.logs import log_event

log = logging.getLogger("trishool_miner.agent.heartbeat")

GpuHealthFn = Callable[[], Awaitable[list[dict[str, Any]]]]
ReportFn = Callable[[dict[str, Any]], Awaitable[None]]


class HeartbeatSender:
    def __init__(
        self,
        send: SendFn,
        in_flight: Callable[[], int],
        interval_s: float,
        gpu_every: int = 4,
        gpu_health_fn: GpuHealthFn | None = None,
        report: ReportFn | None = None,
    ) -> None:
        self._send = send
        self._in_flight = in_flight
        self.interval_s = interval_s
        self.gpu_every = gpu_every
        self._gpu_health = gpu_health_fn or gpu_health
        self._report = report
        self.beat = 0

    async def beat_once(self) -> None:
        self.beat += 1
        await self._send("heartbeat", {"in_flight": self._in_flight()})
        if self._report is not None and self.gpu_every > 0 and self.beat % self.gpu_every == 0:
            try:
                health = await self._gpu_health()
            except Exception:
                health = []
            await self._report({"gpu_health": health})

    async def run(self) -> None:
        try:
            while True:
                await self.beat_once()
                await asyncio.sleep(self.interval_s)
        except LineDownError:
            log_event(log, "heartbeat_stopped")
