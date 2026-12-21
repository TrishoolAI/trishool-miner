"""One customer proof at a time. Up to four more wait; a fifth is told the box is busy.

The proof runs on the caller's task. The line spawns that task, so heartbeats keep going.
Every attest is answered within PROOF_BUDGET_S, waiting included: under the hub's 15 s cap on
the customer path, so the hub gets the box's answer or error code, never silence (night9, 8 Dec).
A queued attest waits at most QUEUE_WAIT_S for the proof ahead of it, then is answered `busy`,
so one slow proof cannot use up everyone's budget. A proof that runs out of time marks dstack as
stalled: for STALL_S, every attest still queued and every new one is answered `timeout` at once.
Each answer is logged once: its code and how long it took (never the nonce or the card).
An operator-attested box (no TEE) never calls dstack: its proof is the box key's signature over the
same statement a TEE box binds into its quote.
An attest with `gpu_evidence: "fresh"` (BX-27) also asks AttestGpu, after the quote, under the
statement's GPU nonce: at most GPU_BUDGET_S, inside FRESH_PROOF_BUDGET_S overall, one collection at
a time through the box's GpuGate. When it can't, the quote still goes back with `gpu_error`.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any, Protocol

from trishool_miner.agent.attest.box_key import BoxKey
from trishool_miner.agent.attest.dstack import AttestError
from trishool_miner.agent.attest.gpu_gate import GpuBusyError, GpuGate
from trishool_miner.agent.attest.operator_attest import FORMAT as OPERATOR_FORMAT
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.logs import log_event
from trishool_miner.protocol import keyset

log = logging.getLogger("trishool_miner.agent.attest")

MAX_WAITING = 4
PROOF_BUDGET_S = 12.0
QUEUE_WAIT_S = 4.0
STALL_S = 30.0
# Fresh GPU evidence (PL-109: AttestGpu took ~50 ms, 286 ms at worst, on a serving 1xH100).
GPU_BUDGET_S = 5.0
FRESH_PROOF_BUDGET_S = PROOF_BUDGET_S + GPU_BUDGET_S
FRESH = "fresh"
GPU_BUSY = "gpu_busy"
GPU_UNAVAILABLE = "gpu_unavailable"
TIMED_OUT = {"error": "timeout"}
BUSY = {"error": "busy"}


class _Bodies(Protocol):
    async def attest_body(self, report_data64: bytes) -> str: ...

    async def info_body(self) -> str: ...


class _GpuBodies(Protocol):
    async def attest_gpu_body(self, nonce32: bytes) -> str: ...


class CustomerAttestor:
    def __init__(
        self,
        dstack: _Bodies | None,
        keys: BoxKeys,
        clock_ms: Callable[[], int],
        subject: Callable[[], dict[str, str]],
        *,
        budget_s: float = PROOF_BUDGET_S,
        queue_wait_s: float = QUEUE_WAIT_S,
        stall_s: float = STALL_S,
        monotonic: Callable[[], float] = time.monotonic,
        box_key: BoxKey | None = None,
        gpu_gate: GpuGate | None = None,
        expect_gpus: bool = True,
        fresh_budget_s: float = FRESH_PROOF_BUDGET_S,
        gpu_budget_s: float = GPU_BUDGET_S,
    ) -> None:
        self._dstack = dstack
        self._box_key = box_key
        self._gpu_gate = gpu_gate or GpuGate(monotonic)
        self._expect_gpus = expect_gpus
        self._fresh_budget_s = fresh_budget_s
        self._gpu_budget_s = gpu_budget_s
        self._budget_s = budget_s
        self._queue_wait_s = queue_wait_s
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

    @property
    def customer_gpu(self) -> bool:
        """Whether this box declares customer_gpu: a dstack box; an operator-attested one has no
        GPU evidence to give."""
        return self._dstack is not None and self._box_key is None

    def card(self) -> bytes:
        """The current card's bytes (see keyset.CardHolder)."""
        return self._card.current(
            self._subject(),
            self._clock_ms(),
            self._keys.session_pubkey,
            self._keys.e2e_key,
            self._keys.receipt_key,
        )

    async def run(self, nonce: str, gpu_evidence: str | None = None) -> dict[str, Any]:
        started = self._monotonic()
        fresh = gpu_evidence == FRESH
        result = await self._run(nonce, started, fresh)
        fields: dict[str, Any] = {"code": result.get("error", "ok")}
        if fresh:
            fields["gpu_code"] = result.get("gpu_error", "ok") if "error" not in result else "none"
        log_event(
            log,
            "attest_answered",
            **fields,
            duration_ms=round((self._monotonic() - started) * 1000),
        )
        return result

    async def _run(self, nonce: str, started: float, fresh: bool) -> dict[str, Any]:
        if not keyset.valid_nonce(nonce):
            return {"error": "bad_nonce"}
        deadline = started + (self._fresh_budget_s if fresh else self._budget_s)
        if self._stalled():
            return TIMED_OUT
        async with self._slots:
            if self._waiting >= MAX_WAITING:
                return BUSY
            self._waiting += 1
        left = self._left(deadline)
        try:
            await asyncio.wait_for(self._proof.acquire(), min(self._queue_wait_s, left))
        except TimeoutError:
            # The queue's own limit means busy; the whole budget gone means timeout.
            return BUSY if self._queue_wait_s < left else TIMED_OUT
        finally:
            async with self._slots:
                self._waiting -= 1
        try:
            if self._stalled():
                return TIMED_OUT
            return await asyncio.wait_for(self._prove(nonce, fresh), self._left(deadline))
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

    async def _prove(self, nonce: str, fresh: bool = False) -> dict[str, Any]:
        raw = self.card()
        digest = keyset.fingerprint(raw)
        statement = keyset.statement_bytes(digest, nonce)
        if self._box_key is not None:
            return operator_attested_result(self._box_key, statement, digest, raw)
        if self._dstack is None:
            raise AttestError("no_prover")
        report = keyset.report_data(statement)
        attestation = await self._dstack.attest_body(report)
        info = await self._dstack.info_body()
        # Without `fresh` no AttestGpu: the GPUs are proven by the boot record inside
        # `attestation` (dstack's boottime_gpu_evidence, its sha256 in the RTMR3 event).
        result = {
            "attestation": attestation,
            "info": info,
            "gpu": "",
            "keyset_digest": digest,
            "card": raw.decode(),
        }
        if fresh:
            gpu, gpu_error = await self._fresh_gpu(keyset.gpu_nonce(statement))
            result["gpu"] = gpu
            if gpu_error:
                result["gpu_error"] = gpu_error
        return result

    async def _fresh_gpu(self, gpu_nonce: bytes) -> tuple[str, str | None]:
        """AttestGpu's body for gpu_nonce, or ("", gpu_error). A timeout here is the GPU's
        budget only; the gate starts its back-off, and the quote still goes back."""
        attest_gpu = getattr(self._dstack, "attest_gpu_body", None)
        if attest_gpu is None or not self._expect_gpus:
            return "", GPU_UNAVAILABLE
        try:
            async with self._gpu_gate.hold():
                return await asyncio.wait_for(attest_gpu(gpu_nonce), self._gpu_budget_s), None
        except GpuBusyError:
            return "", GPU_BUSY
        except TimeoutError:
            log_event(
                log, "attest_gpu_timeout", level=logging.WARNING, elapsed_s=self._gpu_budget_s
            )
            return "", GPU_BUSY
        except AttestError as exc:
            log_event(log, "attest_gpu_failed", code=exc.code)
            return "", GPU_UNAVAILABLE


def operator_attested_result(
    box_key: BoxKey, statement: bytes, keyset_digest: str, card: bytes
) -> dict[str, Any]:
    """An operator-attested box's attest_result: the dstack fields empty, and the box key's
    signature over the exact statement bytes a TEE box would bind into its quote."""
    return {
        "attestation": "",
        "info": "",
        "gpu": "",
        "keyset_digest": keyset_digest,
        "card": card.decode(),
        "operator_attested": {
            "format": OPERATOR_FORMAT,
            "box_key": box_key.public_text,
            "sig": box_key.sign_bytes(statement),
        },
    }
