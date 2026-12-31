"""Only an explicit system extension may request a one-shot DFlash capture."""

import base64
import hashlib
import json
from dataclasses import dataclass, field

import httpx
import pytest

from trishool_miner.agent.serve.policy import BadRequestError, parse_request

from .conftest import ROLE, Engine, Sink, delta, finish, sse, usage

BODY = {
    "messages": [{"role": "user", "content": "hello"}],
    "model": "m",
    "stream": True,
    "trishool": {"cache_salt": "ab" * 32, "client_nonce": None},
}
BLOB = b"\x01\x02" * 30720


@dataclass
class Capturing(Engine):
    takes: list[bytes] = field(default_factory=list)
    take_status: int = 200

    def handler(self, req: httpx.Request) -> httpx.Response:
        if req.url.port == 8002:
            assert req.url.path == "/take" and req.method == "POST"
            self.takes.append(req.content)
            return httpx.Response(self.take_status, content=BLOB, headers={"x-prompt-tokens": "7"})
        return super().handler(req)


def request():
    return parse_request(
        "test", json.dumps({**BODY, "trishool": {**BODY["trishool"], "activation_capture": True}})
    )


def replies():
    return [*sse(ROLE, delta("one"), delta("two"), finish("stop"), usage(cached=0))]


async def test_separate_fresh_namespace_and_result(rig):
    engine = Capturing(parts=replies())
    r = rig(engine, settings={"served_model_name": "served-m"})
    sink = Sink()
    await r.server.handle(request(), sink)
    [sent] = engine.seen
    assert "activation_capture" not in sent and "kv_transfer_params" not in sent
    [token] = engine.takes
    assert len(token) == 32 and sent["cache_salt"] == "df5:" + token.decode()
    data = sink.events[-1]["activation_capture"]
    assert data["layers"] == [82, 88, 94, 100, 106] and data["position"] == 6
    assert data["shape"] == [5, 6144] and data["dtype"] == "bfloat16-le"
    assert base64.b64decode(data["data"]) == BLOB
    assert token.decode() not in str(sink.events)
    assert len(sink.of("done")) == 1


async def test_ordinary_calls_do_no_capture_io(rig):
    engine = Capturing(parts=replies())
    r = rig(engine, settings={"served_model_name": "served-m"})
    req = parse_request("plain", json.dumps(BODY))
    sink = Sink()
    await r.server.handle(req, sink)
    assert engine.seen[0]["cache_salt"] == "ab" * 32 and not engine.takes
    assert "activation_capture" not in str(sink.events)


async def test_missing_capture_leaves_answer_intact(rig):
    engine = Capturing(parts=replies(), take_status=404)
    r = rig(engine, settings={"served_model_name": "served-m"})
    sink = Sink()
    await r.server.handle(request(), sink)
    assert sink.events[-1]["activation_capture"] == {"status": "unavailable"}
    assert len(sink.of("done")) == 1


def test_no_coercion():
    for value in (1, "true", {}):
        with pytest.raises(BadRequestError):
            parse_request(
                "x",
                json.dumps({**BODY, "trishool": {"cache_salt": "x", "activation_capture": value}}),
            )


@pytest.mark.parametrize("size,reported", [(61439, 7), (61441, 7), (61440, 8)])
async def test_wrong_size_or_prompt_never_reaches_the_caller(size, reported):
    from trishool_miner.agent.serve.capture import take

    transport = httpx.MockTransport(
        lambda _: httpx.Response(
            200, headers={"x-prompt-tokens": str(reported)}, content=b"x" * size
        )
    )
    async with httpx.AsyncClient(transport=transport) as client:
        result = await take(client, "http://engine:8000", "b" * 32, 7)
        assert result == {"status": "unavailable"}


async def test_interrupted_request_frees_the_buffer_and_returns_no_sample(rig):
    engine = Capturing(parts=[*sse(ROLE, delta("partial"))])
    r = rig(engine, settings={"served_model_name": "served-m"})
    sink = Sink()
    await r.server.handle(request(), sink)
    # Taken once and thrown away, so the engine's buffer is free again at once.
    [token] = engine.takes
    assert engine.seen[0]["cache_salt"] == "df5:" + token.decode()
    assert "activation_capture" not in str(sink.events)


async def test_unmarked_requests_cannot_use_a_capture_namespace(rig):
    engine = Capturing(parts=replies())
    r = rig(engine, settings={"served_model_name": "served-m"})
    req = parse_request(
        "plain", json.dumps({**BODY, "trishool": {"cache_salt": "df5:" + "a" * 32}})
    )
    sink = Sink()
    await r.server.handle(req, sink)
    assert not engine.seen and not engine.takes
    assert len(sink.of("failed")) == 1


async def test_a_copy_not_yet_finished_is_asked_for_again():
    from trishool_miner.agent.serve.capture import take

    statuses = [404, 404, 200]
    transport = httpx.MockTransport(
        lambda _: httpx.Response(statuses.pop(0), headers={"x-prompt-tokens": "7"}, content=BLOB)
    )
    async with httpx.AsyncClient(transport=transport) as client:
        assert (await take(client, "http://engine:8000", "b" * 32, 7))["status"] == "ok"
    assert not statuses


async def test_the_receipt_covers_the_answer_and_not_the_capture(rig):
    """resp_sha256 is over the answer text: the extra event leaves it as it was."""
    engine = Capturing(parts=replies())
    r = rig(engine, settings={"served_model_name": "served-m"})
    req = request()
    req.receipt_context = {"receipt_id": "0" * 32, "endpoint": "/v1/chat/completions"}
    sink = Sink()
    await r.server.handle(req, sink)
    [done] = sink.of("done")
    assert done["receipt"]["resp_sha256"] == hashlib.sha256(b"onetwo\n[]").hexdigest()
    assert "activation" not in json.dumps(done)


@pytest.mark.parametrize("case", ["sealed", "resume", "image", "proof"])
async def test_a_capture_never_mixes_with_these(rig, case):
    engine = Capturing(parts=replies())
    r = rig(engine, settings={"served_model_name": "served-m"})
    req = request()
    if case == "sealed":
        req.e2e_response_pk = b"k"
    elif case == "resume":
        req.resume = True
    elif case == "image":
        req.messages = [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}
        ]
    else:
        req.params["provider"] = {"require_proof": True}
    sink = Sink()
    await r.server.handle(req, sink)
    assert not engine.seen and not engine.takes
    [failed] = sink.of("failed")
    assert failed["code"] == "invalid_input"
