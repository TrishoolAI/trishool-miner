"""The dstack guest agent client (unix socket): Attest, AttestGpu (PPCIe boxes only), Info,
EmitEvent. Each call is logged once
with its name, result code and duration in ms (never the request or the answer), so a slow or hung
call shows on the box's log (night9, 8 Dec)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from trishool_miner.agent.logs import log_event

log = logging.getLogger("trishool_miner.agent.dstack")

DEFAULT_SOCKET = "/var/run/dstack.sock"
BASE_URL = "http://dstack"
ATTEST_PATH = "/v1/Attest"
ATTEST_FALLBACK_PATH = "/GetQuote"
INFO_PATH = "/Info"
EMIT_EVENT_PATH = "/EmitEvent"
ATTEST_TIMEOUT_S = 30.0
ATTEST_GPU_PATH = "/v1/AttestGpu"
# nvattest collect-evidence over 8 GPUs; dstack serialises its callers, so only a PPCIe box,
# which has no boot record to send instead, calls it.
ATTEST_GPU_TIMEOUT_S = 25.0
INFO_TIMEOUT_S = 15.0
# dstack 0.6.7's guest agent stops queueing a quote after 10 s and answers 503 "the attestation
# queue is busy, retry later" (guest-agent rpc_service.rs ATTEST_QUEUE_TIMEOUT); 0.6.6 kept the
# caller waiting instead. So a busy answer is tried again, a little later, but never past the time
# one call may take: a box on 0.6.7 waits no longer than one on 0.6.6 did.
BUSY = 503
BUSY_RETRIES = 2
BUSY_PAUSE_S = 1.0


class AttestError(Exception):
    """Attestation failure; `code` is a short machine-readable string."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class DstackClient:
    """Internal client for the dstack guest agent. Only collector.py may call it."""

    def __init__(
        self,
        socket_path: str = DEFAULT_SOCKET,
        *,
        attest_path: str = ATTEST_PATH,
        attest_fallback_path: str | None = ATTEST_FALLBACK_PATH,
        info_path: str = INFO_PATH,
        transport: httpx.AsyncBaseTransport | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._monotonic = monotonic
        self._sleep = sleep
        self._last_call_s = 0.0
        self._attest_path = attest_path
        self._attest_fallback_path = attest_fallback_path
        self._info_path = info_path
        self._client = httpx.AsyncClient(
            transport=transport or httpx.AsyncHTTPTransport(uds=socket_path),
            base_url=BASE_URL,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None,
        timeout: float,  # noqa: ASYNC109
    ) -> httpx.Response:
        started = self._monotonic()
        code = "dstack_unavailable"
        try:
            response = await self._client.request(method, path, json=body, timeout=timeout)
            code = str(response.status_code)
            return response
        except asyncio.CancelledError:
            code = "cancelled"
            raise
        except httpx.HTTPError as exc:
            raise AttestError("dstack_unavailable") from exc
        except OSError as exc:
            raise AttestError("dstack_unavailable") from exc
        finally:
            self._last_call_s = self._monotonic() - started
            log_event(
                log,
                "dstack_call",
                step=path.strip("/"),
                code=code,
                duration_ms=round(self._last_call_s * 1000),
            )

    @staticmethod
    def _object(text: str) -> dict[str, Any]:
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise AttestError("dstack_bad_response") from exc
        if not isinstance(data, dict):
            raise AttestError("dstack_bad_response")
        return data

    @staticmethod
    def _text(resp: httpx.Response) -> str:
        if resp.status_code != 200:
            raise AttestError(f"dstack_http_{resp.status_code}")
        return resp.text

    async def attest_body(self, report_data64: bytes) -> str:
        """Exact UTF-8 body of Attest. Join and customer attest both send the GPU flag."""
        if len(report_data64) != 64:
            raise ValueError("report_data must be 64 bytes")
        body = {"report_data": report_data64.hex(), "include_boottime_gpu_evidence": True}
        spent = 0.0
        for attempt in range(BUSY_RETRIES + 1):
            resp = await self._request("POST", self._attest_path, body, ATTEST_TIMEOUT_S)
            spent += self._last_call_s
            if resp.status_code == 404 and self._attest_fallback_path:
                resp = await self._request(
                    "POST", self._attest_fallback_path, body, ATTEST_TIMEOUT_S
                )
                spent += self._last_call_s
            if (
                resp.status_code != BUSY
                or attempt == BUSY_RETRIES
                or spent + BUSY_PAUSE_S >= ATTEST_TIMEOUT_S
            ):
                break
            await self._sleep(BUSY_PAUSE_S)
            spent += BUSY_PAUSE_S
        return self._text(resp)

    async def attest(self, report_data64: bytes) -> dict[str, Any]:
        return self._object(await self.attest_body(report_data64))

    async def attest_gpu_body(self, nonce32: bytes) -> str:
        """Exact UTF-8 body of AttestGpu: fresh GPU evidence for this 32-byte nonce."""
        if len(nonce32) != 32:
            raise ValueError("nonce must be 32 bytes")
        resp = await self._request(
            "POST", ATTEST_GPU_PATH, {"nonce": nonce32.hex()}, ATTEST_GPU_TIMEOUT_S
        )
        return self._text(resp)

    async def info_body(self) -> str:
        """Exact UTF-8 body of Info."""
        resp = await self._request("GET", self._info_path, None, INFO_TIMEOUT_S)
        if resp.status_code == 405:
            resp = await self._request("POST", self._info_path, {}, INFO_TIMEOUT_S)
        return self._text(resp)

    async def info(self) -> dict[str, Any]:
        return self._object(await self.info_body())

    async def emit_event(self, event: str, payload: bytes) -> None:
        """Extends RTMR3 with a runtime event (dstack EmitEvent); it then shows in the event log
        every later quote carries."""
        resp = await self._request(
            "POST", EMIT_EVENT_PATH, {"event": event, "payload": payload.hex()}, INFO_TIMEOUT_S
        )
        if resp.status_code != 200:
            raise AttestError(f"dstack_http_{resp.status_code}")
