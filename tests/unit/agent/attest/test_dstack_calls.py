"""Each dstack call is logged once with its name, result code and duration, never its body."""

from __future__ import annotations

import logging

import httpx
import pytest

from trishool_miner.agent.attest.dstack import AttestError, DstackClient


def client(handler: object, ticks: list[float]) -> DstackClient:
    return DstackClient(
        transport=httpx.MockTransport(handler),  # type: ignore[arg-type]
        monotonic=lambda: ticks.pop(0),
    )


def calls(caplog: pytest.LogCaptureFixture) -> list[dict]:
    return [r.trishool_fields for r in caplog.records if r.getMessage() == "dstack_call"]  # type: ignore[attr-defined]


async def test_a_call_logs_its_name_code_and_milliseconds(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="trishool_miner.agent.dstack")
    dstack = client(lambda request: httpx.Response(200, text='{"quote":"aa"}'), [10.0, 12.5])

    await dstack.attest_body(b"\x01" * 64)

    assert calls(caplog) == [{"step": "v1/Attest", "code": "200", "duration_ms": 2500}]
    assert "01" * 64 not in caplog.text and "quote" not in caplog.text


async def test_a_failed_call_is_logged_too(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="trishool_miner.agent.dstack")

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no socket", request=request)

    dstack = client(refuse, [0.0, 0.25])

    with pytest.raises(AttestError):
        await dstack.info_body()

    assert calls(caplog) == [{"step": "Info", "code": "dstack_unavailable", "duration_ms": 250}]
