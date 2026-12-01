from __future__ import annotations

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

    async def attest(self, report_data64: bytes) -> dict[str, Any]:
        self.attest_calls.append(report_data64)
        return {
            "quote": (FAKE_QUOTE_PREFIX + report_data64).hex(),
            "event_log": "[]",
            "vm_config": {"fake": True},
        }

    async def attest_gpu(self, nonce32: bytes) -> dict[str, Any]:
        self.gpu_calls.append(nonce32)
        return {
            "evidence_list": [
                {"gpu": i, "nonce": nonce32.hex(), "certificate": "fake"}
                for i in range(self.n_gpus)
            ]
        }

    async def info(self) -> dict[str, Any]:
        return {"fake": True}

    async def aclose(self) -> None:
        return None
