from __future__ import annotations

import asyncio
import copy
import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from trishool_miner.protocol.receipt import verify_receipt

from .conftest import ROLE, Engine, Rig, Sink, delta, finish, make_req, sse, usage

RigFactory = Callable[..., Rig]

GOOD = [*sse(ROLE, delta("Hel"), delta("lo"), finish("stop"), usage())]


async def test_completed_receipt_verifies(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD))
    sink = Sink()
    await r.server.handle(make_req(), sink)
    assert sink.types == ["chunk"] * 5 + ["done"]
    assert [c["index"] for c in sink.of("chunk")] == [0, 1, 2, 3, 4]
    assert sink.of("chunk")[1]["data"]["choices"][0]["delta"]["content"] == "Hel"
    done = sink.of("done")[0]
    rc = done["receipt"]
    assert verify_receipt(rc, r.keys.session_pubkey).ok
    assert rc["outcome"] == "completed" and rc["finish_reason"] == "stop"
    assert rc["tokens"] == {"input": 7, "cached_input": 3, "output": 2}
    assert rc["request_id"] == "r1" and rc["client_nonce"] == "nonce-1"
    assert rc["server_id"] == "srv-1" and rc["model_release_id"] == "rel-1"
    t = rc["times"]
    assert t["received_at"] < t["first_token_at"] < t["finished_at"]
    assert done["usage"]["prompt_tokens"] == 7 and done["usage"]["completion_tokens"] == 2
    assert r.server.in_flight == 0
    body = r.engine.seen[0]
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert body["model"] == "served-m" and body["n"] == 1


async def test_tool_calls_finish(rig: RigFactory) -> None:
    tool = {
        "choices": [
            {"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c"}]}, "finish_reason": None}
        ]
    }
    r = rig(Engine(parts=sse(ROLE, tool, finish("tool_calls"), usage(5, 4, 0))))
    sink = Sink()
    await r.server.handle(make_req(), sink)
    rc = sink.of("done")[0]["receipt"]
    assert verify_receipt(rc, r.keys.session_pubkey).ok
    assert rc["finish_reason"] == "tool_calls" and rc["times"]["first_token_at"] is not None


async def test_param_filtering_and_model_lookup(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD), settings={})
    req = make_req(
        params={
            "temperature": 0.5,
            "max_tokens": 9,
            "user": "bob",
            "n": 4,
            "model": "evil",
            "stream": False,
            "guided_json": {},
            "logit_bias": {"1": 5},
        }
    )
    await r.server.handle(req, Sink())
    body = r.engine.seen[0]
    assert body["model"] == "served-m"  # from /v1/models
    assert body["temperature"] == 0.5 and body["max_tokens"] == 9 and body["n"] == 1
    for k in ("user", "guided_json", "logit_bias"):
        assert k not in body
    assert body["stream"] is True


async def test_policy_refused_no_engine_call(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD), settings={"allowed_tiers": ["blue"], "served_model_name": "m"})
    sink = Sink()
    await r.server.handle(make_req(tier="red"), sink)
    assert sink.types == ["done"]
    rc = sink.of("done")[0]["receipt"]
    assert verify_receipt(rc, r.keys.session_pubkey).ok
    assert rc["outcome"] == "policy_refused" and rc["finish_reason"] is None
    assert rc["tokens"] == {"input": 0, "cached_input": 0, "output": 0}
    assert rc["times"]["first_token_at"] is None
    assert r.engine.seen == [] and r.engine.models_calls == 0
    assert sink.of("done")[0]["usage"]["completion_tokens"] == 0


async def test_system_policy_prepended(rig: RigFactory) -> None:
    r = rig(
        Engine(parts=GOOD),
        settings={"served_model_name": "m", "system_policy": {"blue": "POLICY-BLUE"}},
    )
    msgs = [{"role": "system", "content": "caller sys"}, {"role": "user", "content": "q"}]
    await r.server.handle(make_req(messages=msgs), Sink())
    sent = r.engine.seen[0]["messages"]
    assert sent[0] == {"role": "system", "content": "POLICY-BLUE"}
    assert sent[1:] == msgs
    await r.server.handle(make_req("r2", tier="red", messages=msgs), Sink())
    assert r.engine.seen[1]["messages"] == msgs  # no policy for red


async def test_stream_broken_mid_answer_is_interrupted(rig: RigFactory) -> None:
    parts = [*sse(ROLE, delta("a"), delta("b"), done=False), httpx.ReadError("boom")]
    r = rig(Engine(parts=parts))
    sink = Sink()
    await r.server.handle(make_req(), sink)
    rc = sink.of("done")[0]["receipt"]
    assert verify_receipt(rc, r.keys.session_pubkey).ok
    assert rc["outcome"] == "interrupted" and rc["finish_reason"] is None
    assert rc["tokens"]["output"] == 2  # delta count approximation
    assert rc["times"]["first_token_at"] is not None
    assert sink.of("error") == []


async def test_stream_ends_without_finish_is_interrupted(rig: RigFactory) -> None:
    r = rig(Engine(parts=sse(ROLE, delta("a"), done=False)))
    sink = Sink()
    await r.server.handle(make_req(), sink)
    assert sink.of("done")[0]["receipt"]["outcome"] == "interrupted"


async def test_abort_finish_reason_is_interrupted(rig: RigFactory) -> None:
    r = rig(Engine(parts=sse(ROLE, delta("a"), finish("abort"), usage(3, 1, 0))))
    sink = Sink()
    await r.server.handle(make_req(), sink)
    rc = sink.of("done")[0]["receipt"]
    assert rc["outcome"] == "interrupted" and rc["tokens"]["output"] == 1


async def test_first_token_timeout(rig: RigFactory) -> None:
    eng = Engine(parts=[*sse(ROLE, done=False), 10.0])
    r = rig(eng, first_token_timeout_s=0.2)
    sink = Sink()
    await r.server.handle(make_req(), sink)
    rc = sink.of("done")[0]["receipt"]
    assert verify_receipt(rc, r.keys.session_pubkey).ok
    assert rc["outcome"] == "interrupted" and rc["tokens"]["output"] == 0
    assert rc["times"]["first_token_at"] is None
    assert eng.closed == 1


async def test_request_timeout(rig: RigFactory) -> None:
    eng = Engine(parts=[*sse(ROLE, delta("a"), done=False), 10.0])
    r = rig(eng, request_timeout_s=0.3)
    sink = Sink()
    await r.server.handle(make_req(), sink)
    rc = sink.of("done")[0]["receipt"]
    assert rc["outcome"] == "interrupted" and rc["times"]["first_token_at"] is not None
    assert eng.closed == 1


@pytest.mark.parametrize(
    ("body", "code"),
    [
        (
            '{"message": "This model\'s maximum context length is 10 tokens"}',
            "context_length_exceeded",
        ),
        ('{"message": "bad param"}', "bad_request"),
    ],
)
async def test_4xx_error_no_receipt(rig: RigFactory, body: str, code: str) -> None:
    r = rig(Engine(status=400, error_body=body))
    sink = Sink()
    await r.server.handle(make_req(), sink)
    assert sink.types == ["error"]
    err = sink.of("error")[0]
    assert err["code"] == code and err["request_id"] == "r1" and err["message"] == code


async def test_engine_unavailable_no_receipt(rig: RigFactory) -> None:
    for eng in (Engine(connect_error=True), Engine(status=503)):
        r = rig(eng)
        sink = Sink()
        await r.server.handle(make_req(), sink)
        assert sink.types == ["error"] and sink.of("error")[0]["code"] == "engine_unavailable"


async def test_not_admitted(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD), ctx=None)
    sink = Sink()
    await r.server.handle(make_req(), sink)
    assert sink.of("error")[0]["code"] == "not_admitted" and r.engine.seen == []


async def test_line_down_mid_stream_stops_and_sends_no_receipt(rig: RigFactory) -> None:
    eng = Engine(parts=[*sse(ROLE, delta("a"), done=False), 5.0, *sse(delta("b"))])
    r = rig(eng)
    sink = Sink(fail_on_chunk=1)
    await asyncio.wait_for(r.server.handle(make_req(), sink), 3)
    assert "done" not in sink.types and "error" not in sink.types
    assert eng.closed == 1  # engine stream closed -> GPU freed
    assert r.server.in_flight == 0


async def test_drain_lets_in_flight_finish(rig: RigFactory) -> None:
    eng = Engine(
        parts=[*sse(ROLE, delta("a"), done=False), 0.3, *sse(delta("b"), finish(), usage())]
    )
    r = rig(eng)
    sink = Sink()
    task = asyncio.create_task(r.server.handle(make_req(), sink))
    await asyncio.sleep(0.1)
    assert r.server.in_flight == 1
    await r.server.drain(5)
    await task
    assert not r.server.accepting
    assert sink.of("done")[0]["receipt"]["outcome"] == "completed"
    # new requests are refused while draining, then accepted after resume
    s2 = Sink()
    await r.server.handle(make_req("r2"), s2)
    assert s2.types == ["error"] and s2.of("error")[0]["code"] == "draining"
    r.server.resume()
    assert r.server.accepting


async def test_drain_past_deadline_interrupts(rig: RigFactory) -> None:
    eng = Engine(parts=[*sse(ROLE, delta("a"), done=False), 30.0])
    r = rig(eng)
    sink = Sink()
    task = asyncio.create_task(r.server.handle(make_req(), sink))
    await asyncio.sleep(0.1)
    await r.server.drain(0.2)
    await asyncio.wait_for(task, 3)
    rc = sink.of("done")[0]["receipt"]
    assert verify_receipt(rc, r.keys.session_pubkey).ok
    assert rc["outcome"] == "interrupted" and rc["tokens"]["output"] == 1
    assert eng.closed == 1 and r.server.in_flight == 0


async def test_altered_receipt_fails_signature(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD))
    sink = Sink()
    await r.server.handle(make_req(), sink)
    rc: dict[str, Any] = copy.deepcopy(sink.of("done")[0]["receipt"])
    rc["tokens"]["output"] += 100
    res = verify_receipt(rc, r.keys.session_pubkey)
    assert not res.ok and res.failed_step == "signature"


async def test_privacy_markers_never_logged(
    rig: RigFactory, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    logging.getLogger().setLevel(logging.DEBUG)
    answer = [*sse(ROLE, delta("MARKER-ANSWER-Z9"), finish(), usage())]
    ok = rig(Engine(parts=answer))
    broken = rig(Engine(parts=[*sse(delta("MARKER-ANSWER-Z9"), done=False), httpx.ReadError("x")]))
    bad = rig(Engine(status=400, error_body='{"message": "MARKER-PROMPT-Q7 too long"}'))
    sinks: list[Sink] = []
    for i, rr in enumerate((ok, broken, bad)):
        sink = Sink()
        sinks.append(sink)
        req = make_req(f"p{i}", messages=[{"role": "user", "content": "MARKER-PROMPT-Q7"}])
        await rr.server.handle(req, sink)
        assert "MARKER-PROMPT-Q7" not in repr(sink.of("error")) + repr(sink.of("done"))
    text = "\n".join(
        rec.getMessage() + repr(getattr(rec, "trishool_fields", "")) for rec in caplog.records
    )
    assert "MARKER-PROMPT-Q7" not in text and "MARKER-ANSWER-Z9" not in text
    assert "request_done" in text
    assert "MARKER-ANSWER-Z9" in repr(sinks[0].of("chunk"))  # only inside chunk messages
