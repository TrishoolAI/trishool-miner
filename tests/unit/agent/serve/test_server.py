from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from trishool_miner.agent.interfaces import NotQuietError, PrefixCut
from trishool_miner.protocol.receipt import verify_receipt

from .conftest import CTX, ROLE, Engine, Rig, Sink, delta, finish, make_req, sse, usage

RigFactory = Callable[..., Rig]

GOOD = [*sse(ROLE, delta("Hel"), delta("lo"), finish("stop"), usage())]


async def test_completed_receipt_verifies(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD))
    sink = Sink()
    await r.server.handle(make_req(), sink)
    assert sink.types[-1] == "done" and set(sink.types[:-1]) == {"chunk"}
    assert [c["index"] for c in sink.of("chunk")] == list(range(len(sink.of("chunk"))))
    assert [e["choices"][0]["delta"].get("content") for e in sink.events[1:3]] == ["Hel", "lo"]
    assert len(sink.events) == 5
    done = sink.of("done")[0]
    rc = done["receipt"]
    assert verify_receipt(rc, r.keys.session_pubkey).ok
    assert rc["outcome"] == "completed" and rc["finish_reason"] == "stop"
    assert rc["tokens"] == {"input": 7, "cached_input": 3, "output": 2}
    assert rc["request_id"] == "r1" and rc["client_nonce"] == "nonce-1"
    assert rc["server_id"] == "srv-1" and rc["model_release_id"] == "rel-1"
    t = rc["times"]
    assert t["received_at"] < t["first_token_at"] < t["finished_at"]
    assert set(done) == {"request_id", "receipt"}
    assert r.server.in_flight == 0
    body = r.engine.seen[0]
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert body["cache_salt"] == "salt-1"
    assert body["model"] == "served-m" and body["n"] == 1


async def test_the_engine_is_told_to_write_no_tool_call_when_none_are_offered(
    rig: RigFactory,
) -> None:
    r = rig(Engine(parts=GOOD))

    await r.server.handle(make_req(params={"temperature": 0.2}), Sink())

    assert r.engine.seen[0]["bad_words"] == ["<tool_call>"]


async def test_the_engine_may_call_tools_that_are_offered(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD))
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]

    await r.server.handle(make_req(params={"tools": tools}), Sink())

    assert "bad_words" not in r.engine.seen[0]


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
            "chat_template_kwargs": {"enable_thinking": False},
            "parallel_tool_calls": True,
            "reasoning_effort": "low",
            "logit_bias": {"1": 5},
            "chat_template": "evil.jinja",
            "kv_transfer_params": {"from": "x"},
            "priority": 3,
            "request_id": "nope",
            "mm_processor_kwargs": {"image": 1},
        }
    )
    await r.server.handle(req, Sink())
    body = r.engine.seen[0]
    assert body["model"] == "served-m"  # from /v1/models
    assert body["temperature"] == 0.5 and body["max_tokens"] == 9 and body["n"] == 1
    assert "user" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["parallel_tool_calls"] is True
    assert body["reasoning_effort"] == "low"
    assert body["logit_bias"] == {"1": 5}
    for key in (
        "chat_template",
        "kv_transfer_params",
        "priority",
        "request_id",
        "mm_processor_kwargs",
    ):
        assert key not in body
    assert body["stream"] is True
    assert body["cache_salt"] == "salt-1"


async def test_platform_salt_reaches_the_engine_and_usage_is_unchanged(rig: RigFactory) -> None:
    running = {
        "choices": [{"index": 0, "delta": {"content": "a" * 30}, "finish_reason": None}],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 1,
            "prompt_tokens_details": {"cached_tokens": 16},
        },
    }
    final = usage(20, 2, 16)
    r = rig(Engine(parts=sse(running, finish("stop"), final)))
    sink = Sink()
    await r.server.handle(
        make_req(
            cache_salt="platform-salt",
            params={
                "temperature": 0.2,
                "cache_salt": "customer-salt",
                "stream_options": {"continuous_usage_stats": True},
            },
        ),
        sink,
    )
    body = r.engine.seen[0]
    assert body["cache_salt"] == "platform-salt"
    assert "customer-salt" not in json.dumps(body)
    assert body["stream_options"] == {"continuous_usage_stats": True, "include_usage": True}
    assert [e["usage"] for e in sink.events if "usage" in e] == [running["usage"], final["usage"]]
    assert sink.of("done")[0]["receipt"]["tokens"]["cached_input"] == 16


async def test_policy_marker_is_forwarded_and_the_code_name_stays(rig: RigFactory) -> None:
    from trishool_miner.agent.serve.server import FAILED_CODES

    marker = "[[TRISHOOL_POLICY_REFUSED]]"
    parts = sse(ROLE, delta(marker), finish("stop"), usage())
    r = rig(Engine(parts=parts), settings={"served_model_name": "m"})
    sink = Sink()
    await r.server.handle(make_req(), sink)
    assert sink.types[-1] == "done"
    assert marker in json.dumps(sink.msgs)
    assert FAILED_CODES["policy_refused"] == "policy_refused"
    assert r.server.in_flight == 0


async def test_held_events_are_flushed_in_order(rig: RigFactory) -> None:
    r = rig(Engine(parts=sse(ROLE, delta("a" * 30), delta("b"), finish("stop"), usage())))
    sink = Sink()
    await r.server.handle(make_req(), sink)
    texts = [e["choices"][0]["delta"].get("content") for e in sink.events if e["choices"]]
    assert texts == [None, "a" * 30, "b", None]
    assert sink.types[-1] == "done"


async def test_messages_are_forwarded_unchanged(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD), settings={"served_model_name": "m"})
    msgs = [{"role": "system", "content": "caller sys"}, {"role": "user", "content": "q"}]
    await r.server.handle(make_req(messages=msgs), Sink())
    assert r.engine.seen[0]["messages"] == msgs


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
    assert sink.of("failed") == []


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
    ("status", "body", "code"),
    [
        (
            400,
            '{"message": "This model\'s maximum context length is 10 tokens"}',
            "context_too_long",
        ),
        # The engine refusing the request itself (#90: tool_choice "none" on some templates):
        # the same on every box, so the customer's to fix, never a retryable engine_error.
        (400, '{"message": "bad param"}', "invalid_request"),
        (422, '{"message": "bad param"}', "invalid_request"),
        (400, '{"message": "cannot identify image file \'x.jpg\'"}', "invalid_input"),
        (400, "OSError: while loading image data", "invalid_input"),
        (
            400,
            '{"message": "maximum context length; cannot identify image file"}',
            "context_too_long",
        ),
    ],
)
async def test_4xx_error_no_receipt(rig: RigFactory, status: int, body: str, code: str) -> None:
    r = rig(Engine(status=status, error_body=body))
    sink = Sink()
    await r.server.handle(make_req(), sink)
    assert sink.msgs == [("failed", {"request_id": "r1", "code": code})]


# vLLM 0.35 refuses some requests only once streaming has begun: HTTP 200, then this one frame and
# [DONE]. Captured live 13 Dec 2026 (response_format json_schema with a bad type).
VLLM_STREAM_400 = (
    b'data: {"error":{"message":"Grammar error: Invalid type: not-a-type",'
    b'"type":"BadRequestError","param":null,"code":400}}\n\n'
    b"data: [DONE]\n\n"
)


def _error_frame(code: Any, message: str = "bad param") -> dict[str, Any]:
    return {"error": {"message": message, "type": "BadRequestError", "param": None, "code": code}}


@pytest.mark.parametrize(
    ("parts", "code"),
    [
        ([VLLM_STREAM_400], "invalid_request"),
        (sse(_error_frame(422)), "invalid_request"),
        (sse(_error_frame("400")), "invalid_request"),
        (
            sse(_error_frame(400, "This model's maximum context length is 10 tokens")),
            "context_too_long",
        ),
        (sse(_error_frame(400, "cannot identify image file 'x.jpg'")), "invalid_input"),
        # Not the customer's: the box's engine failed, or said nothing usable.
        (sse(_error_frame(500)), "engine_error"),
        (sse(_error_frame(429)), "engine_error"),
        (sse(_error_frame(404)), "engine_error"),
        (sse(_error_frame(None)), "engine_error"),
        (sse({"error": "oops"}), "engine_error"),
    ],
)
async def test_an_error_frame_before_any_token_is_classed_like_an_http_error(
    rig: RigFactory, parts: list[Any], code: str
) -> None:
    # 13 Dec 2026: the frame above came back to the customer as a retryable 503 that counted
    # against the box (outcome interrupted, reason engine_finish).
    r = rig(Engine(parts=parts))
    sink = Sink()
    await r.server.handle(make_req(), sink)
    assert sink.msgs == [("failed", {"request_id": "r1", "code": code})]


def test_every_failed_code_the_box_sends_is_one_the_spec_allows() -> None:
    from trishool_miner.agent.serve.server import FAILED_CODES

    from ..wire.spec import failed_codes

    assert set(FAILED_CODES.values()) <= failed_codes()


async def test_engine_unavailable_no_receipt(rig: RigFactory) -> None:
    for eng in (
        Engine(connect_error=True),
        Engine(status=503),
        Engine(error=httpx.RemoteProtocolError("engine exited")),
        Engine(status=500, error_body="cannot identify image file"),
        Engine(status=404, error_body="cannot identify image file"),
        Engine(status=408, error_body="while loading image data"),
        Engine(status=429, error_body="cannot identify image file"),
    ):
        r = rig(eng)
        sink = Sink()
        await r.server.handle(make_req(), sink)
        assert sink.msgs == [("failed", {"request_id": "r1", "code": "engine_error"})]


async def test_not_admitted(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD), ctx=None)
    sink = Sink()
    await r.server.handle(make_req(), sink)
    assert sink.of("failed")[0]["code"] == "overloaded" and r.engine.seen == []


async def test_line_down_mid_stream_stops_and_sends_no_receipt(rig: RigFactory) -> None:
    eng = Engine(parts=[*sse(ROLE, delta("a" * 30), done=False), 5.0, *sse(delta("b"))])
    r = rig(eng)
    sink = Sink(fail_on_chunk=1)
    await asyncio.wait_for(r.server.handle(make_req(), sink), 3)
    assert "done" not in sink.types and "failed" not in sink.types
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
    assert s2.msgs == [("failed", {"request_id": "r2", "code": "overloaded"})]
    r.server.resume()
    assert r.server.accepting


# The quiet gate (box_protocol_v1.md "PPCIe proof"): a multi-GPU box proves its GPUs only when no
# answer is in flight, and takes none while it proves; it never waits by turning work away.


async def test_a_quiet_moment_turns_new_answers_away_until_it_ends(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD))
    held = Sink()

    async with r.server.quiet_moment(1.0):
        await r.server.handle(make_req("held"), held)
    after = Sink()
    await r.server.handle(make_req("after"), after)

    assert held.msgs == [("failed", {"request_id": "held", "code": "overloaded"})]
    assert after.of("done")


async def test_a_quiet_moment_waits_for_the_answer_in_flight_to_finish(rig: RigFactory) -> None:
    eng = Engine(
        parts=[*sse(ROLE, delta("a"), done=False), 0.2, *sse(delta("b"), finish(), usage())]
    )
    r = rig(eng)
    sink = Sink()
    task = asyncio.create_task(r.server.handle(make_req(), sink))
    await asyncio.sleep(0.05)

    async with r.server.quiet_moment(5.0):
        in_flight_inside = r.server.in_flight
    await task

    assert in_flight_inside == 0
    assert sink.of("done")[0]["receipt"]["outcome"] == "completed"


async def test_a_box_never_quiet_in_time_keeps_serving_and_says_so(rig: RigFactory) -> None:
    eng = Engine(parts=[*sse(ROLE, delta("a"), done=False), 30.0])
    r = rig(eng)
    task = asyncio.create_task(r.server.handle(make_req(), Sink()))
    await asyncio.sleep(0.05)

    with pytest.raises(NotQuietError):
        async with r.server.quiet_moment(0.05):
            pass
    second = Sink()
    second_task = asyncio.create_task(r.server.handle(make_req("r2"), second))
    await asyncio.sleep(0.05)

    assert r.server.in_flight == 2
    assert second.of("failed") == []
    for t in (task, second_task):
        t.cancel()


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
        assert "MARKER-PROMPT-Q7" not in repr(sink.of("failed")) + repr(sink.of("done"))
    text = "\n".join(
        rec.getMessage() + repr(getattr(rec, "trishool_fields", "")) for rec in caplog.records
    )
    assert "MARKER-PROMPT-Q7" not in text and "MARKER-ANSWER-Z9" not in text
    assert "request_done" in text
    assert "MARKER-ANSWER-Z9" in repr(sinks[0].of("chunk"))  # only inside chunk messages


async def test_forwards_whole_events_and_never_the_engine_done_marker(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD))
    sink = Sink()
    await r.server.handle(make_req(), sink)
    data = "".join(chunk["data"] for chunk in sink.of("chunk"))
    assert data.startswith("data: {") and data.endswith("}\n\n")
    assert "[DONE]" not in data
    assert data.count("\n\n") == 5
    assert all(
        chunk["data"].startswith("data: ") and chunk["data"].endswith("\n\n")
        for chunk in sink.of("chunk")
    )


async def test_first_event_goes_at_once_and_the_rest_bundles(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD), chunk_interval_s=60.0)
    sink = Sink()
    await r.server.handle(make_req(), sink)
    assert sink.types == ["chunk", "chunk", "done"]
    assert sink.of("chunk")[0]["data"].count("\n\n") == 1
    assert sink.of("chunk")[1]["data"].count("\n\n") == 4  # the rest, in one last chunk
    assert [c["index"] for c in sink.of("chunk")] == [0, 1]


async def test_safe_text_goes_out_at_once_even_if_the_engine_then_stalls(rig: RigFactory) -> None:
    eng = Engine(parts=[*sse(ROLE, delta("a" * 30), done=False), 30.0])
    r = rig(eng, chunk_interval_s=60.0)
    sink = Sink()
    task = asyncio.create_task(r.server.handle(make_req(), sink))
    for _ in range(50):
        await asyncio.sleep(0.01)
        if sink.types:
            break
    assert sink.types == ["chunk"]
    task.cancel()


async def test_cancel_stops_the_answer_and_sends_nothing_more(rig: RigFactory) -> None:
    eng = Engine(parts=[*sse(ROLE, delta("a" * 30), done=False), 30.0])
    r = rig(eng, chunk_interval_s=60.0)
    sink = Sink()
    task = asyncio.create_task(r.server.handle(make_req(), sink))
    for _ in range(50):
        await asyncio.sleep(0.01)
        if sink.types:
            break
    r.server.cancel("r1")
    await asyncio.wait_for(task, 3)
    assert sink.types == ["chunk"]  # what was already sent; no done, no failed
    assert eng.closed == 1 and r.server.in_flight == 0


async def test_cancel_of_an_unknown_request_is_ignored(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD))
    r.server.cancel("nobody")
    sink = Sink()
    await r.server.handle(make_req(), sink)
    assert sink.types[-1] == "done"


async def test_refuses_beyond_the_declared_in_flight_limit(rig: RigFactory) -> None:
    eng = Engine(parts=[*sse(ROLE, done=False), 30.0])
    r = rig(eng, max_in_flight=1)
    first = asyncio.create_task(r.server.handle(make_req("r1"), Sink()))
    await asyncio.sleep(0.05)
    sink = Sink()
    await r.server.handle(make_req("r2"), sink)
    assert sink.msgs == [("failed", {"request_id": "r2", "code": "overloaded"})]
    first.cancel()


async def test_the_first_chunk_is_when_a_fingerprint_is_checked(rig: RigFactory) -> None:
    class Recorder:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def bind(self, _send: object) -> None:
            return None

        def spawn(self, req: object, _messages: object, model: str) -> None:
            self.calls.append(f"{req.request_id}:{model}")  # type: ignore[attr-defined]

    recorder = Recorder()
    r = rig(Engine(parts=GOOD), cache=recorder)
    req = make_req()
    req.prefix = (PrefixCut("ab" * 16, 0, 1),)
    await r.server.handle(req, Sink())
    assert recorder.calls == ["r1:served-m"]


async def test_a_request_with_a_receipt_context_gets_a_v2_receipt(rig: RigFactory) -> None:
    from trishool_miner.protocol.receipt_v2 import answer_sha256, signature_ok

    r = rig(Engine(parts=GOOD))
    sink = Sink()
    req = make_req()
    req.receipt_context = {
        "receipt_id": "rcpt-06H4RJS6RT593FK4QV8XV6TBB4",
        "request_id": "chatcmpl-" + "0" * 32,
        "endpoint": "/v1/chat/completions",
        "req_sha256": "ab" * 32,
    }

    await r.server.handle(req, sink)

    rc = sink.of("done")[0]["receipt"]
    assert signature_ok(rc, r.keys.session_pubkey)
    assert (rc["v"], rc["receipt_id"], rc["req_sha256"]) == (
        2,
        "rcpt-06H4RJS6RT593FK4QV8XV6TBB4",
        "ab" * 32,
    )
    assert rc["resp_sha256"] == answer_sha256("Hello")
    assert rc["usage"] == {"prompt_tokens": 7, "cached_tokens": 3, "completion_tokens": 2}
    assert rc["model"] == "served-m" and rc["served"]["sealed"] is False


async def test_a_request_without_a_receipt_context_still_gets_v1(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD))
    sink = Sink()

    await r.server.handle(make_req(), sink)

    assert sink.of("done")[0]["receipt"]["v"] == "trishool-receipt-v1"


async def test_an_aci_receipt_rides_with_v2_when_the_platform_asks(rig: RigFactory) -> None:
    from trishool_miner.protocol.aci_receipt import receipt_sha256, signature_ok

    ctx = dataclasses.replace(CTX, keyset_digest="sha256:" + "11" * 32)
    r = rig(Engine(parts=GOOD), ctx=ctx)
    sink = Sink()
    req = make_req()
    req.receipt_context = {
        "receipt_id": "rcpt-06H4RJS6RT593FK4QV8XV6TBB4",
        "request_id": "chatcmpl-" + "0" * 32,
        "endpoint": "/v1/chat/completions",
        "req_sha256": "ab" * 32,
        "aci": True,
    }

    await r.server.handle(req, sink)

    done = sink.of("done")[0]
    aci = done["aci_receipt"]
    assert signature_ok(aci, r.keys.session_pubkey)
    assert (aci["api_version"], aci["receipt_id"], aci["chat_id"]) == (
        "aci/1",
        "rcpt-06H4RJS6RT593FK4QV8XV6TBB4",
        "chatcmpl-" + "0" * 32,
    )
    assert aci["workload_keyset_digest"] == "sha256:" + "11" * 32
    assert aci["event_log"][0] == {
        "type": "request.received",
        "body_hash": "sha256:" + req.received_sha256,
    }
    assert aci["event_log"][-1]["receipt_sha256"] == receipt_sha256(done["receipt"])


@pytest.mark.parametrize(("asks", "digest"), [(False, "sha256:" + "11" * 32), (True, None)])
async def test_no_aci_receipt_unless_asked_and_a_card_exists(
    rig: RigFactory, asks: bool, digest: str | None
) -> None:
    r = rig(Engine(parts=GOOD), ctx=dataclasses.replace(CTX, keyset_digest=digest))
    sink = Sink()
    req = make_req()
    req.receipt_context = {"receipt_id": "rcpt-06H4RJS6RT593FK4QV8XV6TBB4", "aci": asks}

    await r.server.handle(req, sink)

    assert "aci_receipt" not in sink.of("done")[0]


class LineSink(Sink):
    """Checks every message the way the line does before sending: signed, encoded, parsed."""

    def __init__(self, keys: Any) -> None:
        super().__init__()
        self.keys = keys
        self.seq = 0

    async def __call__(self, type: str, body: dict[str, Any]) -> None:
        from trishool_miner.protocol import messages, signing

        self.seq += 1
        message = signing.sign(
            self.keys.session_private,
            {"v": messages.VERSION, "type": type, "seq": self.seq, "body": body},
        )
        messages.parse(messages.encode(message), sender="box")
        await super().__call__(type, body)


async def test_a_done_with_an_aci_receipt_passes_the_lines_own_check(rig: RigFactory) -> None:
    """The night5 bug: `done` with aci_receipt failed the box's outgoing check -> engine_error."""
    r = rig(Engine(parts=GOOD), ctx=dataclasses.replace(CTX, keyset_digest="sha256:" + "11" * 32))
    sink = LineSink(r.keys)
    req = make_req()
    req.receipt_context = {"receipt_id": "rcpt-06H4RJS6RT593FK4QV8XV6TBB4", "aci": True}

    await r.server.handle(req, sink)

    assert sink.of("failed") == []
    assert sink.of("done")[0]["aci_receipt"]["api_version"] == "aci/1"


async def test_an_aci_receipt_that_cannot_be_built_never_fails_the_request(
    rig: RigFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = rig(Engine(parts=GOOD), ctx=dataclasses.replace(CTX, keyset_digest="sha256:" + "11" * 32))

    def broken(*_args: Any, **_kw: Any) -> dict[str, Any]:
        raise ValueError("bad field")

    monkeypatch.setattr(r.server._receipts, "build_aci", broken)
    sink = LineSink(r.keys)
    req = make_req()
    req.receipt_context = {"receipt_id": "rcpt-06H4RJS6RT593FK4QV8XV6TBB4", "aci": True}

    await r.server.handle(req, sink)

    done = sink.of("done")[0]
    assert sink.of("failed") == [] and "aci_receipt" not in done and done["receipt"]["v"] == 2


def _v2_req(cache_salt: str = "salt-1") -> Any:
    req = make_req(cache_salt=cache_salt)
    req.receipt_context = {"receipt_id": "rcpt-CACHE", "endpoint": "/v1/chat/completions"}
    return req


async def test_a_v2_receipt_signs_the_account_salt_the_engine_got(rig: RigFactory) -> None:
    from trishool_miner.protocol.receipt_v2 import signature_ok

    r = rig(Engine(parts=GOOD))
    sink = Sink()

    await r.server.handle(_v2_req(), sink)

    rc = sink.of("done")[0]["receipt"]
    assert r.engine.seen[0]["cache_salt"] == "salt-1"
    assert rc["cache"] == {"salted": True, "scope": "account"}
    assert signature_ok(rc, r.keys.session_pubkey)


async def test_a_request_without_an_account_salt_signs_scope_none(rig: RigFactory) -> None:
    """The block follows the salt actually put on the engine request, never a constant: no
    salt is scope none, never salted."""
    r = rig(Engine(parts=GOOD))
    sink = Sink()

    await r.server.handle(_v2_req(cache_salt=""), sink)

    assert sink.of("done")[0]["receipt"]["cache"] == {"salted": False, "scope": "none"}


async def test_a_v1_receipt_carries_no_cache_block(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD))
    sink = Sink()

    await r.server.handle(make_req(), sink)

    assert "cache" not in sink.of("done")[0]["receipt"]


# Per-feature counts for the heartbeat; never any request text.
TOOL = {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c"}]}}]}
THINK = {"choices": [{"index": 0, "delta": {"reasoning_content": "hm"}, "finish_reason": None}]}
IMAGE = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        ],
    }
]
TOOLS = {"tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]}


async def test_a_plain_request_counts_no_feature(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD))

    await r.server.handle(make_req(), Sink())

    assert r.server.features.fields() == {}


async def test_a_tool_request_and_its_parsed_tool_call_are_counted(rig: RigFactory) -> None:
    r = rig(Engine(parts=sse(ROLE, TOOL, finish("tool_calls"), usage(5, 4, 0))))

    await r.server.handle(make_req(params=dict(TOOLS)), Sink())

    assert r.server.features.fields() == {"tool_requests": 1, "tool_calls_parsed": 1}


async def test_a_tool_request_answered_in_plain_text_counts_no_parsed_call(
    rig: RigFactory,
) -> None:
    r = rig(Engine(parts=GOOD))

    await r.server.handle(make_req(params=dict(TOOLS)), Sink())

    assert r.server.features.fields() == {"tool_requests": 1}


async def test_a_reply_with_a_reasoning_field_is_counted_once(rig: RigFactory) -> None:
    r = rig(Engine(parts=sse(ROLE, THINK, THINK, delta("ok"), finish("stop"), usage())))

    await r.server.handle(make_req(), Sink())

    assert r.server.features.fields() == {"reasoning_replies": 1}


async def test_image_requests_and_failed_image_requests_are_counted(rig: RigFactory) -> None:
    served = rig(Engine(parts=GOOD))
    refused = rig(Engine(status=400, error_body='{"message": "bad image"}'))

    await served.server.handle(make_req(messages=IMAGE), Sink())
    await refused.server.handle(make_req(messages=IMAGE), Sink())

    assert served.server.features.fields() == {"image_requests": 1}
    assert refused.server.features.fields() == {"image_requests": 1, "image_failed": 1}


async def test_a_finished_answer_with_no_usage_is_never_signed_completed(rig: RigFactory) -> None:
    """M2: the engine ends with a finish frame but no usage frame (the stream broke between
    them): the receipt says interrupted, never completed with made-up counts."""
    r = rig(Engine(parts=sse(ROLE, delta("a"), delta("b"), finish("stop"))))
    sink = Sink()

    await r.server.handle(make_req(), sink)

    rc = sink.of("done")[0]["receipt"]
    assert verify_receipt(rc, r.keys.session_pubkey).ok
    assert rc["outcome"] == "interrupted" and rc["finish_reason"] is None
    assert rc["tokens"]["output"] == 2


async def test_a_customer_who_turns_usage_off_still_gets_a_counted_receipt_and_no_usage_frame(
    rig: RigFactory,
) -> None:
    """M2: `include_usage: false` reaches the engine as true, so the receipt carries the
    engine's counts; the usage-only frame is left out of what the customer sees."""
    r = rig(Engine(parts=GOOD))
    sink = Sink()

    await r.server.handle(make_req(params={"stream_options": {"include_usage": False}}), sink)

    assert r.engine.seen[0]["stream_options"] == {"include_usage": True}
    rc = sink.of("done")[0]["receipt"]
    assert rc["outcome"] == "completed"
    assert rc["tokens"] == {"input": 7, "cached_input": 3, "output": 2}
    assert all("usage" not in event for event in sink.events)


async def test_every_answer_the_box_takes_reaches_the_engine_at_once() -> None:
    """A box under load held 100 answers on its engine and failed every one past that with
    engine_error after 10 s: its engine client kept at most 100 connections (httpx's default)
    under a box limit above 100, so the rest waited for a connection until the 10 s pool
    timeout. The box's own in-flight limit is the only cap."""
    from trishool_miner.agent.config import MAX_IN_FLIGHT_LIMIT
    from trishool_miner.agent.keys import BoxKeys
    from trishool_miner.agent.serve import RequestServer

    opened = 0
    all_open = asyncio.Event()

    async def hold(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal opened
        opened += 1
        if opened == MAX_IN_FLIGHT_LIMIT:
            all_open.set()
        await reader.read()
        writer.close()

    engine = await asyncio.start_server(hold, "127.0.0.1", 0)
    port = engine.sockets[0].getsockname()[1]
    server = RequestServer(
        f"http://127.0.0.1:{port}",
        BoxKeys.generate(),
        lambda: CTX,
        lambda: {"served_model_name": "served-m"},
        max_in_flight=MAX_IN_FLIGHT_LIMIT,
    )
    answers = [
        asyncio.create_task(server.handle(make_req(f"r{n}"), Sink()))
        for n in range(MAX_IN_FLIGHT_LIMIT)
    ]

    try:
        await asyncio.wait_for(all_open.wait(), 5)
    finally:
        for answer in answers:
            answer.cancel()
        await asyncio.gather(*answers, return_exceptions=True)
        engine.close()

    assert opened == MAX_IN_FLIGHT_LIMIT


# A reasoning model opens every answer with a think marker the engine's parser hides, so the
# engine's chunk for that token is empty. It is still the first generated token (spec §Receipts).
HIDDEN = {"choices": [{"index": 0, "delta": {}, "finish_reason": None}]}


async def test_a_one_token_answer_the_parser_hid_is_signed_completed_with_a_first_token(
    rig: RigFactory,
) -> None:
    """PL-102: `max_tokens: 1` on a reasoning model: the only token is the hidden think marker."""
    only = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
    r = rig(Engine(parts=sse(ROLE, only, usage(7, 1, 0))))
    sink = Sink()

    await r.server.handle(make_req(), sink)

    rc = sink.of("done")[0]["receipt"]
    assert verify_receipt(rc, r.keys.session_pubkey).ok
    assert rc["outcome"] == "completed" and rc["finish_reason"] == "length"
    assert rc["tokens"]["output"] == 1
    t = rc["times"]
    assert t["first_token_at"] is not None
    assert t["received_at"] <= t["first_token_at"] <= t["finished_at"]


async def test_a_one_token_v2_receipt_passes_the_receipt_check(rig: RigFactory) -> None:
    """PL-102: on receipt v2 too, a completed one-token answer carries its first token, as the
    hub's format check requires (shared vector receipt_v2.json, `format_cases`)."""
    from trishool_miner.protocol.receipt_v2 import signature_ok

    only = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
    r = rig(Engine(parts=sse(ROLE, only, usage(7, 1, 0))))
    sink = Sink()
    req = make_req()
    req.receipt_context = {
        "receipt_id": "rcpt-06H4RJS6RT593FK4QV8XV6TBB4",
        "request_id": "chatcmpl-" + "0" * 32,
        "endpoint": "/v1/chat/completions",
        "req_sha256": "ab" * 32,
    }

    await r.server.handle(req, sink)

    rc = sink.of("done")[0]["receipt"]
    assert signature_ok(rc, r.keys.session_pubkey)
    assert rc["outcome"] == "completed" and rc["usage"]["completion_tokens"] == 1
    t = rc["times"]
    assert t["first_token_at"] is not None
    assert t["received_at"] <= t["first_token_at"] <= t["finished_at"]


async def test_first_token_time_is_the_first_hidden_token_not_the_first_visible_one(
    rig: RigFactory,
) -> None:
    """PL-102: two parser-empty chunks, then text: the first token is the first empty chunk."""
    eng = Engine(parts=sse(ROLE, HIDDEN, HIDDEN, delta("hi"), finish("stop"), usage(7, 3, 0)))
    r = rig(eng, clock_ms=lambda: 1_000_000 + 1_000 * eng.sent)
    sink = Sink()

    await r.server.handle(make_req(), sink)

    rc = sink.of("done")[0]["receipt"]
    assert rc["outcome"] == "completed"
    assert rc["times"]["first_token_at"] == 1_000_000 + 1_000 * 2  # ROLE, then the first HIDDEN


async def test_hidden_tokens_keep_the_first_token_timeout_from_firing(rig: RigFactory) -> None:
    """PL-102: an answer that opens with hidden tokens past the first-token wait still finishes."""
    later = sse(delta("hi"), finish("stop"), usage(7, 2, 0))
    eng = Engine(parts=[*sse(ROLE, HIDDEN, done=False), 0.4, *later])
    r = rig(eng, first_token_timeout_s=0.2)
    sink = Sink()

    await r.server.handle(make_req(), sink)

    rc = sink.of("done")[0]["receipt"]
    assert rc["outcome"] == "completed" and rc["finish_reason"] == "stop"


async def test_vllms_opening_role_chunk_is_not_a_token_so_a_stall_after_it_times_out(
    rig: RigFactory,
) -> None:
    """PL-102: vLLM opens with `{"role": "assistant", "content": ""}`; an engine that stalls after
    it has generated nothing yet, so the first-token wait still applies."""
    vllm_role = {
        "choices": [
            {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
        ]
    }
    eng = Engine(parts=[*sse(vllm_role, done=False), 10.0])
    r = rig(eng, first_token_timeout_s=0.2)
    sink = Sink()

    await r.server.handle(make_req(), sink)

    rc = sink.of("done")[0]["receipt"]
    assert rc["outcome"] == "interrupted" and rc["times"]["first_token_at"] is None


SGLANG = {"served_model_name": "served-m", "engine": "sglang"}


async def test_an_sglang_engine_is_barred_from_the_tool_call_marker_by_logit_bias(
    rig: RigFactory,
) -> None:
    """SGLang has no `bad_words` and ignores it silently (TEE test 24 Dec); the marker is one
    token in the Qwen family, so its logit is pushed to the floor instead. Looked up once."""
    r = rig(Engine(parts=GOOD), settings=SGLANG)

    await r.server.handle(make_req(params={"temperature": 0.2}), Sink())
    await r.server.handle(make_req("r2", params={"temperature": 0.2}), Sink())

    assert [body.get("logit_bias") for body in r.engine.seen] == [{"151657": -100}] * 2
    assert all("bad_words" not in body for body in r.engine.seen)
    assert r.engine.tokenized == [
        {"model": "served-m", "prompt": "<tool_call>", "add_special_tokens": False}
    ]


async def test_the_marker_bias_keeps_the_customer_s_own_logit_bias(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD), settings=SGLANG)

    await r.server.handle(make_req(params={"logit_bias": {"42": 3.0}}), Sink())

    assert r.engine.seen[0]["logit_bias"] == {"42": 3.0, "151657": -100}


async def test_a_marker_of_several_tokens_is_left_alone_on_sglang(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD, marker_tokens=[27, 14172, 29]), settings=SGLANG)

    await r.server.handle(make_req(), Sink())

    assert "logit_bias" not in r.engine.seen[0]
    assert "bad_words" not in r.engine.seen[0]


async def test_an_sglang_engine_offering_tools_gets_no_marker_bias(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD), settings=SGLANG)
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]

    await r.server.handle(make_req(params={"tools": tools}), Sink())

    assert "logit_bias" not in r.engine.seen[0]
    assert r.engine.tokenized == []


@pytest.mark.parametrize("reason", ["abort", "server_interrupted"])
async def test_an_sglang_abort_is_an_interrupted_answer(rig: RigFactory, reason: str) -> None:
    """SGLang's own finish reasons for a request it gave up on are never signed completed."""
    r = rig(Engine(parts=sse(ROLE, delta("Hel"), finish(reason), usage())), settings=SGLANG)
    sink = Sink()

    await r.server.handle(make_req(), sink)
    rc = sink.of("done")[0]["receipt"]

    assert rc["outcome"] == "interrupted"
    assert rc["finish_reason"] is None
