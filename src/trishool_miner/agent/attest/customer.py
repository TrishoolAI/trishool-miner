"""One customer proof at a time. Up to four more wait; a fifth is told the box is busy.

The proof runs on the caller's task. The line spawns that task, so heartbeats keep going.
Every attest is answered within PROOF_BUDGET_S (the hub gives up at 60 s), waiting included.
A proof that runs out of time marks dstack as stalled: for STALL_S, every attest still queued
and every new one is answered `timeout` at once instead of waiting its own full budget.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any, Protocol

from trishool_miner.agent.attest.dstack import AttestError
from trishool_miner.agent.attest.gpu_cache import CurrentGpu
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.logs import log_event
from trishool_miner.protocol import keyset

log = logging.getLogger("trishool_miner.agent.attest")

MAX_WAITING = 4
PROOF_BUDGET_S = 50.0
STALL_S = 30.0
TIMED_OUT = {"error": "timeout"}


class _Bodies(Protocol):
    async def attest_body(self, report_data64: bytes) -> str: ...

    async def info_body(self) -> str: ...


class CustomerAttestor:
    def __init__(
        self,
        dstack: _Bodies,
        keys: BoxKeys,
        clock_ms: Callable[[], int],
        subject: Callable[[], dict[str, str]],
        *,
        budget_s: float = PROOF_BUDGET_S,
        stall_s: float = STALL_S,
        monotonic: Callable[[], float] = time.monotonic,
        gpu_evidence: Callable[[], CurrentGpu | None] | None = None,
    ) -> None:
        self._dstack = dstack
        self._gpu_evidence = gpu_evidence or (lambda: None)
        self._budget_s = budget_s
        self._stall_s = stall_s
        self._monotonic = monotonic
        self._stalled_until = 0.0
        self._keys = keys
        self._clock_ms = clock_ms
        self._subject = subject
        self._slots = asyncio.Lock()
        self._proof = asyncio.Lock()
        self._waiting = 0
        self._card = keyset.CardHolder()

    def card(self) -> bytes:
        """The current card's bytes (see keyset.CardHolder)."""
        return self._card.current(
            self._subject(),
            self._clock_ms(),
            self._keys.session_pubkey,
            self._keys.e2e_key,
            self._keys.receipt_key,
        )

    async def run(self, nonce: str) -> dict[str, Any]:
        if not keyset.valid_nonce(nonce):
            return {"error": "bad_nonce"}
        deadline = self._monotonic() + self._budget_s
        if self._stalled():
            return TIMED_OUT
        async with self._slots:
            if self._waiting >= MAX_WAITING:
                return {"error": "busy"}
            self._waiting += 1
        try:
            await asyncio.wait_for(self._proof.acquire(), self._left(deadline))
        except TimeoutError:
            return TIMED_OUT
        finally:
            async with self._slots:
                self._waiting -= 1
        try:
            if self._stalled():
                return TIMED_OUT
            return await asyncio.wait_for(self._prove(nonce), self._left(deadline))
        except TimeoutError:
            self._stalled_until = self._monotonic() + self._stall_s
            log_event(log, "attest_timeout", level=logging.WARNING, elapsed_s=self._budget_s)
            return TIMED_OUT
        except AttestError as exc:
            return {"error": exc.code}
        finally:
            self._proof.release()

    def _stalled(self) -> bool:
        return self._monotonic() < self._stalled_until

    def _left(self, deadline: float) -> float:
        return max(0.0, deadline - self._monotonic())

    async def _prove(self, nonce: str) -> dict[str, str]:
        raw = self.card()
        digest = keyset.fingerprint(raw)
        statement = keyset.statement_bytes(digest, nonce)
        report = keyset.report_data(statement)
        attestation = await self._dstack.attest_body(report)
        info = await self._dstack.info_body()
        # No AttestGpu: the GPUs are proven by the boot record inside `attestation` (dstack's
        # boottime_gpu_evidence, its sha256 in the RTMR3 `gpu-attestation` event), and by the
        # current hub-asked evidence, bound by a second quote. The first quote stays exactly
        # Phala's (upper report_data zero), so Phala's SDK still checks it.
        answer = {
            "attestation": attestation,
            "info": info,
            "gpu": "",
            "keyset_digest": digest,
            "card": raw.decode(),
        }
        gpu_now = self._gpu_evidence()
        if gpu_now is not None:
            bound = report[:32] + gpu_now.binding
            answer["gpu_attestation"] = await self._dstack.attest_body(bound)
            answer["gpu_evidence_sha256"] = gpu_now.sha256.hex()
            answer["gpu_refresh_nonce"] = gpu_now.nonce
        return answer
