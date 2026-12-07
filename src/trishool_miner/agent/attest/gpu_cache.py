"""The box's current GPU evidence: AttestGpu for a nonce the hub chose (order gpu_refresh), run in
the background and kept, so a proof never waits on the GPU (spec: GPU proof, refresh).

One run at a time, holding the GPU tools (no nvidia-smi meanwhile), each given REFRESH_BUDGET_S.
A run that times out may still hold dstack's lock (dstack keeps AttestGpu going for up to 300 s
and serialises every caller), so no new run starts until that could have ended. A failed refresh
keeps the older evidence: the hub judges how fresh it is.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from trishool_miner.agent.attest.dstack import AttestError
from trishool_miner.agent.attest.gpu import GpuTools
from trishool_miner.agent.logs import log_event
from trishool_miner.protocol import binding, keyset

log = logging.getLogger("trishool_miner.agent.attest")

REFRESH_BUDGET_S = 120.0
DSTACK_HOLDS_S = 300.0
OK = "ok"
BUSY = "busy"
REFUSED = "refused"
TIMEOUT = "timeout"
FAILED = "gpu_attest_failed"


class _GpuBody(Protocol):
    async def gpu_body(self, nonce32: bytes) -> str: ...


@dataclass(frozen=True)
class CurrentGpu:
    nonce: str  # the hub's, hex
    body: str  # AttestGpu's exact UTF-8 body
    sha256: bytes  # of body's bytes

    @property
    def binding(self) -> bytes:
        return binding.gpu_binding(self.sha256)

    def ref(self) -> dict[str, str]:
        return {"nonce": self.nonce, "evidence_sha256": self.sha256.hex()}


class GpuEvidenceCache:
    def __init__(
        self,
        dstack: _GpuBody,
        tools: GpuTools,
        *,
        budget_s: float = REFRESH_BUDGET_S,
        dstack_holds_s: float = DSTACK_HOLDS_S,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._dstack = dstack
        self._tools = tools
        self._budget_s = budget_s
        self._dstack_holds_s = dstack_holds_s
        self._monotonic = monotonic
        self._running = False
        self._abandoned_until = 0.0
        self.current: CurrentGpu | None = None

    async def refresh(self, nonce: str) -> str:
        """Collect evidence for the hub's nonce and keep it; returns order_result's code."""
        if not keyset.valid_nonce(nonce):
            return REFUSED
        if self._running or self._monotonic() < self._abandoned_until:
            return BUSY
        self._running = True
        try:
            async with self._tools.exclusive():
                body = await asyncio.wait_for(
                    self._dstack.gpu_body(bytes.fromhex(nonce)), self._budget_s
                )
        except TimeoutError:
            self._abandoned_until = self._monotonic() + self._dstack_holds_s
            log_event(log, "gpu_refresh_timeout", level=logging.WARNING)
            return TIMEOUT
        except AttestError as exc:
            log_event(log, "gpu_refresh_failed", level=logging.WARNING, code=exc.code)
            return FAILED
        finally:
            self._running = False
        self.current = CurrentGpu(nonce, body, hashlib.sha256(body.encode()).digest())
        return OK
