from __future__ import annotations

import json
from typing import Any

FAKE_QUOTE_PREFIX = b"FAKEQUOTE"


def fake_quote_report_data(quote_hex: str) -> bytes:
    raw = bytes.fromhex(quote_hex)
    if not raw.startswith(FAKE_QUOTE_PREFIX):
        raise ValueError("not a fake quote")
    return raw[len(FAKE_QUOTE_PREFIX) :]


class FakeDstack:
    """DstackClient stand-in for tests and non-TEE local development."""

    def __init__(self, n_gpus: int = 2) -> None:
        self.n_gpus = n_gpus
        self.attest_calls: list[bytes] = []
        self.gpu_calls: list[bytes] = []
        self.events: list[tuple[str, bytes]] = []
        self.app_compose = '{"fake":true}'

    async def attest(self, report_data64: bytes) -> dict[str, Any]:
        self.attest_calls.append(report_data64)
        return {
            "quote": (FAKE_QUOTE_PREFIX + report_data64).hex(),
            "event_log": "[]",
            "vm_config": {"fake": True},
        }

    async def attest_body(self, report_data64: bytes) -> str:
        """Raw body for the customer proof. Join code that overrides `attest` still runs."""
        return _compact(await self.attest(report_data64))

    async def attest_gpu(self, nonce32: bytes) -> dict[str, Any]:
        self.gpu_calls.append(nonce32)
        return {
            "evidence_list": [
                {"gpu": i, "nonce": nonce32.hex(), "certificate": "fake"}
                for i in range(self.n_gpus)
            ]
        }

    async def gpu_body(self, nonce32: bytes) -> str:
        return _compact(await self.attest_gpu(nonce32))

    async def info(self) -> dict[str, Any]:
        return {"fake": True, "tcb_info": _compact({"app_compose": self.app_compose})}

    async def emit_event(self, event: str, payload: bytes) -> None:
        self.events.append((event, payload))

    async def info_body(self) -> str:
        return _compact(await self.info())


def _compact(value: dict[str, Any]) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)

    async def aclose(self) -> None:
        return None
