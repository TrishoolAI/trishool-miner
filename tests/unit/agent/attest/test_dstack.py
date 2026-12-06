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


async def test_bad_response_and_gpu() -> None:
    c = client(httpx.MockTransport(lambda r: httpx.Response(200, text="nope")))
    with pytest.raises(AttestError) as e:
        await c.attest_gpu(bytes(32))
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
