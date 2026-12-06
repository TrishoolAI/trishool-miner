from __future__ import annotations

import json
from typing import Any

import httpx

DEFAULT_SOCKET = "/var/run/dstack.sock"
BASE_URL = "http://dstack"
ATTEST_PATH = "/v1/Attest"
ATTEST_FALLBACK_PATH = "/GetQuote"
ATTEST_GPU_PATH = "/v1/AttestGpu"
ATTEST_GPU_FALLBACK_PATH = "/AttestGpu"
INFO_PATH = "/Info"
EMIT_EVENT_PATH = "/EmitEvent"
ATTEST_TIMEOUT_S = 30.0
ATTEST_GPU_TIMEOUT_S = 120.0
INFO_TIMEOUT_S = 15.0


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
        attest_gpu_path: str = ATTEST_GPU_PATH,
        attest_gpu_fallback_path: str | None = ATTEST_GPU_FALLBACK_PATH,
        info_path: str = INFO_PATH,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._attest_path = attest_path
        self._attest_fallback_path = attest_fallback_path
        self._attest_gpu_path = attest_gpu_path
        self._attest_gpu_fallback_path = attest_gpu_fallback_path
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
        try:
            return await self._client.request(method, path, json=body, timeout=timeout)
        except httpx.HTTPError as exc:
            raise AttestError("dstack_unavailable") from exc
        except OSError as exc:
            raise AttestError("dstack_unavailable") from exc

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
        resp = await self._request("POST", self._attest_path, body, ATTEST_TIMEOUT_S)
        if resp.status_code == 404 and self._attest_fallback_path:
            resp = await self._request("POST", self._attest_fallback_path, body, ATTEST_TIMEOUT_S)
        return self._text(resp)

    async def attest(self, report_data64: bytes) -> dict[str, Any]:
        return self._object(await self.attest_body(report_data64))

    async def gpu_body(self, nonce32: bytes) -> str:
        """Exact UTF-8 body of AttestGpu. `nonce32` is the 32-byte statement hash."""
        if len(nonce32) != 32:
            raise ValueError("nonce must be 32 bytes")
        body = {"nonce": nonce32.hex()}
        resp = await self._request("POST", self._attest_gpu_path, body, ATTEST_GPU_TIMEOUT_S)
        if resp.status_code == 404 and self._attest_gpu_fallback_path:
            resp = await self._request(
                "POST", self._attest_gpu_fallback_path, body, ATTEST_GPU_TIMEOUT_S
            )
        if resp.status_code == 501:
            raise AttestError("gpu_attestation_unavailable")
        return self._text(resp)

    async def attest_gpu(self, nonce32: bytes) -> dict[str, Any]:
        return self._object(await self.gpu_body(nonce32))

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
