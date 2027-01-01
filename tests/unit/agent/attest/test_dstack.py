import json

import httpx
import pytest

from trishool_miner.agent.attest.dstack import AttestError, DstackClient


def client(handler: httpx.MockTransport) -> DstackClient:
    return DstackClient(transport=handler)


async def test_attest_ok() -> None:
    seen: list[httpx.Request] = []

    def h(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"quote": "aa", "event_log": "[]"})

    out = await client(httpx.MockTransport(h)).attest(bytes(64))
    assert out == {"quote": "aa", "event_log": "[]"}
    assert seen[0].url.path == "/v1/Attest"
    assert json.loads(seen[0].content) == {
        "report_data": "00" * 64,
        "include_boottime_gpu_evidence": True,
    }


async def test_fallback_getquote() -> None:
    paths: list[str] = []

    def h(req: httpx.Request) -> httpx.Response:
        paths.append(req.url.path)
        if req.url.path == "/v1/Attest":
            return httpx.Response(404)
        return httpx.Response(200, json={"quote": "bb"})

    assert (await client(httpx.MockTransport(h)).attest(bytes(64)))["quote"] == "bb"
    assert paths == ["/v1/Attest", "/GetQuote"]


async def test_http_500() -> None:
    c = client(httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(AttestError) as e:
        await c.attest(bytes(64))
    assert e.value.code == "dstack_http_500"


async def test_bad_response() -> None:
    c = client(httpx.MockTransport(lambda r: httpx.Response(200, text="nope")))
    with pytest.raises(AttestError) as e:
        await c.attest(bytes(64))
    assert e.value.code == "dstack_bad_response"


async def test_unavailable_real_socket(tmp_path: object) -> None:
    c = DstackClient(f"{tmp_path}/missing.sock")
    with pytest.raises(AttestError) as e:
        await c.attest(bytes(64))
    assert e.value.code == "dstack_unavailable"


async def test_real_unix_socket(tmp_path: object) -> None:
    import asyncio
    import os
    import tempfile

    path = os.path.join(tempfile.mkdtemp(), "d.sock")

    async def serve(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        await r.readuntil(b"\r\n\r\n")
        body = b'{"nonce_ok": true}'
        w.write(
            b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n"
            + f"content-length: {len(body)}\r\nconnection: close\r\n\r\n".encode()
            + body
        )
        await w.drain()
        w.close()

    server = await asyncio.start_unix_server(serve, path=path)
    try:
        # POST body may still be in flight; reading headers is enough for this canned reply
        out = await DstackClient(path).info()
        assert out == {"nonce_ok": True}
    finally:
        server.close()
        await server.wait_closed()


async def test_emit_event_extends_rtmr3_through_dstack() -> None:
    seen: list[httpx.Request] = []

    def h(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={})

    await client(httpx.MockTransport(h)).emit_event("trishool.model-weights", b"{}")
    assert seen[0].url.path == "/EmitEvent"
    assert json.loads(seen[0].content) == {"event": "trishool.model-weights", "payload": "7b7d"}

    refusing = client(httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(AttestError, match="dstack_http_500"):
        await refusing.emit_event("e", b"")


# --- dstack 0.6.7: a busy quote queue answers 503 after 10 s instead of waiting -------------------


def busy_then(answers: list[int], seen: list[str]) -> httpx.MockTransport:
    def h(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.path)
        code = answers.pop(0)
        if code == 503:
            return httpx.Response(503, text="the attestation queue is busy, retry later")
        return httpx.Response(code, json={"quote": "cc"})

    return httpx.MockTransport(h)


async def test_a_busy_quote_queue_is_tried_again() -> None:
    seen: list[str] = []
    pauses: list[float] = []

    async def sleep(seconds: float) -> None:
        pauses.append(seconds)

    c = DstackClient(transport=busy_then([503, 503, 200], seen), sleep=sleep)

    assert (await c.attest(bytes(64)))["quote"] == "cc"
    assert seen == ["/v1/Attest"] * 3
    assert pauses == [1.0, 1.0]


async def test_a_queue_still_busy_after_the_retries_is_an_error() -> None:
    seen: list[str] = []

    async def sleep(seconds: float) -> None:
        return None

    c = DstackClient(transport=busy_then([503, 503, 503, 200], seen), sleep=sleep)

    with pytest.raises(AttestError) as e:
        await c.attest(bytes(64))
    assert e.value.code == "dstack_http_503"
    assert len(seen) == 3


async def test_no_retry_once_the_time_for_one_call_is_spent() -> None:
    # 0.6.6 made a caller wait up to ATTEST_TIMEOUT_S; a 0.6.7 box must not wait longer.
    seen: list[str] = []
    clock = iter([0.0, 29.5])  # the one call took 29.5 s

    async def sleep(seconds: float) -> None:
        raise AssertionError("no pause: the time is spent")

    c = DstackClient(
        transport=busy_then([503, 200], seen), sleep=sleep, monotonic=lambda: next(clock, 29.5)
    )

    with pytest.raises(AttestError) as e:
        await c.attest(bytes(64))
    assert e.value.code == "dstack_http_503"
    assert seen == ["/v1/Attest"]


@pytest.mark.parametrize("code", [500, 400])
async def test_other_errors_are_not_retried(code: int) -> None:
    seen: list[str] = []
    c = DstackClient(transport=busy_then([code, 200], seen))

    with pytest.raises(AttestError) as e:
        await c.attest(bytes(64))
    assert e.value.code == f"dstack_http_{code}"
    assert seen == ["/v1/Attest"]
