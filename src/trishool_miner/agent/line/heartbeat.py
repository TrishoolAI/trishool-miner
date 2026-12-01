"""Heartbeat task: every 15 s; GPU health on every Nth beat."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from trishool_miner.agent.attest.gpu import gpu_health
from trishool_miner.agent.interfaces import LineDownError, SendFn
from trishool_miner.agent.logs import log_event
from trishool_miner.protocol.messages import Heartbeat, dump_body

log = logging.getLogger("trishool_miner.agent.heartbeat")

Snapshot = Callable[
    [], Awaitable[dict[str, Any]]
]  # {state, in_flight, queue, ready, model_release_id}
GpuHealthFn = Callable[[], Awaitable[list[dict[str, Any]]]]


class HeartbeatSender:
    def __init__(
        self,
        send: SendFn,
        snapshot: Snapshot,
        interval_s: float = 15.0,
        gpu_every: int = 4,
        gpu_health_fn: GpuHealthFn | None = None,
    ) -> None:
        self._send = send
        self._snapshot = snapshot
        self.interval_s = interval_s
        self.gpu_every = gpu_every
        self._gpu_health = gpu_health_fn or gpu_health
        self.beat = 0

    async def body(self) -> dict[str, Any]:
        self.beat += 1
        snap = await self._snapshot()
        health: list[dict[str, Any]] | None = None
        if self.gpu_every > 0 and self.beat % self.gpu_every == 0:
            try:
                health = await self._gpu_health()
            except Exception:
                health = []
        return dump_body(
            Heartbeat.model_validate(
                {
                    "state": snap["state"],
                    "load": {"in_flight": snap["in_flight"], "queue": snap.get("queue", 0)},
                    "engine": {
                        "ready": snap["ready"],
                        "model_release_id": snap.get("model_release_id"),
                    },
                    "gpu_health": health,
                    "beat": self.beat,
                }
            )
        )

    async def run(self) -> None:
        try:
            while True:
                await self._send("heartbeat", await self.body())
                await asyncio.sleep(self.interval_s)
        except LineDownError:
            log_event(log, "heartbeat_stopped")
