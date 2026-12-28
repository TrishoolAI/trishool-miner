"""Sealed requests: the in-repo opener performs the customer's steps."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PrivateKey

from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.logs import JsonFormatter
from trishool_miner.agent.serve.sealed import accept_e2e, mix_salt
from trishool_miner.protocol import signing
from trishool_miner.protocol.e2e import E2EError, Opener, OpenerError, open_request
from trishool_miner.protocol.keyset import DAY_MS, HOUR_MS
from trishool_miner.protocol.messages import MAX_FRAME_BYTES

from .conftest import ROLE, Engine, Rig, Sink, delta, finish, make_req, sse, usage

PROMPT = "p-e2e-secret-prompt"
PLATFORM = "platform-salt-secret"
CUSTOMER = "customer-salt-secret"
GOOD = [*sse(ROLE, delta("Hel"), delta("lo"), finish("stop"), usage())]


def _keys() -> BoxKeys:
    return BoxKeys.generate(now_ms=0)


def _body(content: str = PROMPT, **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "served-m",
        "messages": [{"role": "user", "content": content}],
    }
    body.update(extra)
    return body


def _headers(nbytes: int, **extra: Any) -> dict[str, Any]:
    headers: dict[str, Any] = {
        "model": "served-m",
        "max_tokens": 16,
        "body_bytes": nbytes,
        "stream": False,
        "path": "/v1/chat/completions",
    }
    headers.update(extra)
    return headers


def _trishool(salt: str = PLATFORM) -> dict[str, Any]:
    return {"client_nonce": "n-1", "cache_salt": salt}


def _accept(keys: BoxKeys, opener: Opener, body: dict[str, Any], **header_extra: Any) -> Any:
    blob, nbytes = opener.seal_blob(body)
    opened = open_request(keys, blob, 0)
    return accept_e2e("r1", opened, _headers(nbytes, **header_extra), _trishool(), "served-m")


async def test_opener_opens_a_non_streamed_answer(rig: Any) -> None:
    r: Rig = rig(Engine(parts=GOOD))
    opener = Opener(signing.from_text(r.keys.e2e_key))
    body = _body(cache_salt=CUSTOMER)
    req = _accept(r.keys, opener, body)
    sink = Sink()
    await r.server.handle(req, sink)

    assert [c["index"] for c in sink.of("chunk")] == [0]
    data = json.loads(sink.of("chunk")[0]["data"])
    opened = opener.open_answer(data)
    assert opened["object"] == "chat.completion"
    assert opened["choices"][0]["message"]["content"] == "Hello"
    assert data["usage"]["completion_tokens"] == 2
    assert sink.types[-1] == "done"
    engine = r.engine.seen[0]
    mixed = hashlib.sha256(PLATFORM.encode() + b"\x00" + CUSTOMER.encode()).hexdigest()
    assert engine["cache_salt"] == mixed
    assert engine["max_tokens"] == 16 and engine["stream"] is True and engine["model"] == "served-m"
    dumped = json.dumps(engine)
    assert CUSTOMER not in dumped and PLATFORM not in dumped and PROMPT not in json.dumps(data)


async def test_opener_opens_a_stream_including_sealed_done(rig: Any) -> None:
    r: Rig = rig(Engine(parts=GOOD))
    opener = Opener(signing.from_text(r.keys.e2e_key))
    req = _accept(r.keys, opener, _body(stream=True), stream=True)
    sink = Sink()
    await r.server.handle(req, sink)

    pieces = [json.loads(chunk["data"]) for chunk in sink.of("chunk")]
    assert set(pieces[0]) == {"e2e_init"}
    assert any("usage" in piece and "e2e" not in piece for piece in pieces)
    assert opener.open_stream(pieces) == ["Hel", "lo"]
    assert sink.types[-1] == "done"


def test_opener_rejects_a_skipped_piece_and_a_stream_with_no_sealed_done() -> None:
    public = MLKEM768PrivateKey.generate().public_key().public_bytes_raw()
    opener = Opener(public)
    with pytest.raises(OpenerError) as skipped:
        opener.open_stream(opener.forge_stream([(0, "a"), (2, "[DONE]")]))
    assert skipped.value.code == "skipped"
    with pytest.raises(OpenerError) as missing:
        opener.open_stream(opener.forge_stream([(0, "a"), (1, "b")]))
    assert missing.value.code == "missing_done"


def test_an_old_box_stream_has_no_end_piece() -> None:
    opener = Opener(MLKEM768PrivateKey.generate().public_key().public_bytes_raw())

    assert opener.open_stream_end(opener.forge_stream([(0, "a"), (1, "[DONE]")])) is None


def test_opener_refuses_a_second_or_changed_end_piece() -> None:
    opener = Opener(MLKEM768PrivateKey.generate().public_key().public_bytes_raw())
    pieces = opener.forge_stream([(0, "a"), (1, "[DONE]")], end={"finish_reason": "stop"})
    changed = [*pieces[:2], {**pieces[2], "e2e_end": pieces[2]["e2e_end"][:-4] + "AAAA"}]

    with pytest.raises(OpenerError) as twice:
        opener.open_stream_end([*pieces[:3], pieces[2], pieces[3]])
    with pytest.raises(E2EError):
        opener.open_stream_end([*changed, pieces[3]])

    assert twice.value.code == "second_end"
    assert opener.open_stream_end(pieces) == {"finish_reason": "stop"}


def test_a_changed_ciphertext_byte_fails_open_and_does_not_consume_the_ct() -> None:
    keys = _keys()
    opener = Opener(signing.from_text(keys.e2e_key))
    blob, _nbytes = opener.seal_blob(_body())
    raw = bytearray(base64.b64decode(blob))
    raw[1100] ^= 0x01
    changed = base64.b64encode(bytes(raw)).decode()
    with pytest.raises(E2EError) as failed:
        open_request(keys, changed, 0)
    assert failed.value.code == "e2e_open_failed"
    assert PROMPT not in str(failed.value)
    opened = open_request(keys, blob, 0)
    assert opened.body["messages"][0]["content"] == PROMPT
    with pytest.raises(E2EError) as replay:
        open_request(keys, blob, 0)
    assert replay.value.code == "e2e_replay"


def test_the_same_ct_twice_is_e2e_replay() -> None:
    keys = _keys()
    opener = Opener(signing.from_text(keys.e2e_key))
    blob, _nbytes = opener.seal_blob(_body("once"))
    open_request(keys, blob, 0)
    with pytest.raises(E2EError) as replay:
        open_request(keys, blob, 0)
    assert replay.value.code == "e2e_replay"


def test_a_wrong_max_tokens_header_is_e2e_header_mismatch() -> None:
    keys = _keys()
    opener = Opener(signing.from_text(keys.e2e_key))
    blob, nbytes = opener.seal_blob(_body(max_tokens=50))
    opened = open_request(keys, blob, 0)
    with pytest.raises(E2EError) as mismatch:
        accept_e2e("r1", opened, _headers(nbytes, max_tokens=8), _trishool(), "served-m")
    assert mismatch.value.code == "e2e_header_mismatch"


def test_a_body_model_other_than_the_loaded_one_is_e2e_model_mismatch() -> None:
    keys = _keys()
    opener = Opener(signing.from_text(keys.e2e_key))
    blob, nbytes = opener.seal_blob(_body(model="other-model"))
    opened = open_request(keys, blob, 0)
    with pytest.raises(E2EError) as mismatch:
        accept_e2e("r1", opened, _headers(nbytes, model="other-model"), _trishool(), "served-m")
    assert mismatch.value.code == "e2e_model_mismatch"
    blob2, nbytes2 = opener.seal_blob(_body())
    opened2 = open_request(keys, blob2, 0)
    with pytest.raises(E2EError) as unloaded:
        accept_e2e("r2", opened2, _headers(nbytes2), _trishool(), None)
    assert unloaded.value.code == "e2e_model_mismatch"


def test_a_blob_sealed_to_a_different_key_does_not_return_plaintext() -> None:
    keys = _keys()
    other = MLKEM768PrivateKey.generate().public_key().public_bytes_raw()
    alien = Opener(other)
    blob, _nbytes = alien.seal_blob(_body())
    with pytest.raises(E2EError) as failed:
        open_request(keys, blob, 0)
    assert failed.value.code == "e2e_open_failed"
    assert PROMPT not in str(failed.value)


def test_gzip_output_over_64_mib_is_e2e_open_failed() -> None:
    keys = _keys()
    opener = Opener(signing.from_text(keys.e2e_key))
    blob, _nbytes = opener.seal_blob(_body("A" * (MAX_FRAME_BYTES + 1)))
    with pytest.raises(E2EError) as failed:
        open_request(keys, blob, 0)
    assert failed.value.code == "e2e_open_failed"
    digest = hashlib.sha256(base64.b64decode(blob)[:1088]).digest()
    assert digest not in keys._opened.get(keys.e2e_key, set())


def test_previous_key_opens_inside_its_hour() -> None:
    keys = _keys()
    public = signing.from_text(keys.e2e_key)
    keys.rotate_e2e(DAY_MS)
    opener = Opener(public)
    blob, _nbytes = opener.seal_blob(_body("still-open"))
    opened = open_request(keys, blob, DAY_MS + HOUR_MS - 1)
    assert opened.body["messages"][0]["content"] == "still-open"
    with pytest.raises(E2EError) as replay:
        open_request(keys, blob, DAY_MS + HOUR_MS - 1)
    assert replay.value.code == "e2e_replay"
    later, _nbytes = opener.seal_blob(_body("too-late"))
    with pytest.raises(E2EError) as closed:
        open_request(keys, later, DAY_MS + HOUR_MS)
    assert closed.value.code == "e2e_open_failed"
    assert "too-late" not in str(closed.value)


def test_platform_salt_alone_when_the_body_has_none() -> None:
    keys = _keys()
    opener = Opener(signing.from_text(keys.e2e_key))
    request = _accept(keys, opener, _body("hi"))
    assert request.cache_salt == PLATFORM
    assert CUSTOMER not in json.dumps(request.params)


async def test_prompt_text_is_absent_from_log_records(rig: Any) -> None:
    r: Rig = rig(Engine(parts=GOOD))
    opener = Opener(signing.from_text(r.keys.e2e_key))
    req = _accept(r.keys, opener, _body(cache_salt=CUSTOMER))
    buf: list[str] = []

    class _Grab(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            buf.append(JsonFormatter().format(record))
            buf.append(repr(record.__dict__))

    handler = _Grab()
    logger = logging.getLogger("trishool_miner")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        await r.server.handle(req, Sink())
    finally:
        logger.removeHandler(handler)
    haystack = "\n".join(buf)
    assert PROMPT not in haystack
    assert PLATFORM not in haystack
    assert CUSTOMER not in haystack


async def test_a_normal_request_still_completes_on_the_old_path(rig: Any) -> None:
    r: Rig = rig(Engine(parts=GOOD))
    sink = Sink()
    await r.server.handle(make_req(), sink)
    assert sink.types[-1] == "done"
    assert [event["choices"][0]["delta"].get("content") for event in sink.events[1:3]] == [
        "Hel",
        "lo",
    ]
    assert "e2e" not in sink.of("chunk")[0]["data"]
    assert r.engine.seen[0]["cache_salt"] == "salt-1"


async def test_a_sealed_request_with_a_receipt_context_proves_its_seal_in_a_v2_receipt(
    rig: Any,
) -> None:
    import base64
    import hashlib

    from trishool_miner.protocol.receipt_v2 import signature_ok

    r: Rig = rig(Engine(parts=GOOD))
    opener = Opener(signing.from_text(r.keys.e2e_key))
    blob, nbytes = opener.seal_blob(_body(trishool_prefix_key="ab" * 32))
    opened = open_request(r.keys, blob, 0)
    req = accept_e2e("r1", opened, _headers(nbytes), _trishool(), "served-m")
    req.receipt_context = {"receipt_id": "rcpt-SEALED", "endpoint": "/v1/e2e/chat/completions"}
    sink = Sink()

    await r.server.handle(req, sink)

    assert "trishool_prefix_key" not in r.engine.seen[0]
    rc = sink.of("done")[0]["receipt"]
    raw = base64.b64decode(blob)
    assert signature_ok(rc, r.keys.session_pubkey)
    assert rc["served"]["sealed"] is True
    assert rc["e2ee"]["request_blob_sha256"] == hashlib.sha256(raw).hexdigest()
    assert rc["e2ee"]["kem_ct_sha256"] == hashlib.sha256(raw[:1088]).hexdigest()
    assert rc["req_sha256"] == opened.plain_sha256


async def _sealed_receipt(rig: Any, **body: Any) -> tuple[Rig, dict[str, Any]]:
    r: Rig = rig(Engine(parts=GOOD))
    opener = Opener(signing.from_text(r.keys.e2e_key))
    blob, nbytes = opener.seal_blob(_body(**body))
    req = accept_e2e("r1", open_request(r.keys, blob, 0), _headers(nbytes), _trishool(), "served-m")
    req.receipt_context = {"receipt_id": "rcpt-SEALED", "endpoint": "/v1/e2e/chat/completions"}
    sink = Sink()
    await r.server.handle(req, sink)
    return r, sink.of("done")[0]["receipt"]


async def test_a_sealed_request_with_its_own_salt_signs_account_and_customer(rig: Any) -> None:
    r, rc = await _sealed_receipt(rig, cache_salt=CUSTOMER)

    assert r.engine.seen[0]["cache_salt"] == mix_salt(PLATFORM, CUSTOMER)
    assert rc["cache"] == {"salted": True, "scope": "account_and_customer"}


async def test_a_sealed_request_without_its_own_salt_signs_account(rig: Any) -> None:
    r, rc = await _sealed_receipt(rig)

    assert r.engine.seen[0]["cache_salt"] == PLATFORM
    assert rc["cache"] == {"salted": True, "scope": "account"}


def test_a_body_naming_one_of_the_loads_served_aliases_is_accepted() -> None:
    keys = _keys()
    opener = Opener(signing.from_text(keys.e2e_key))
    blob, nbytes = opener.seal_blob(_body(model="public-m"))
    opened = open_request(keys, blob, 0)
    req = accept_e2e(
        "r1", opened, _headers(nbytes, model="public-m"), _trishool(), "served-m", ("public-m",)
    )
    assert req.request_id == "r1"
    blob2, nbytes2 = opener.seal_blob(_body(model="other-model"))
    opened2 = open_request(keys, blob2, 0)
    with pytest.raises(E2EError) as other:
        accept_e2e(
            "r2",
            opened2,
            _headers(nbytes2, model="other-model"),
            _trishool(),
            "served-m",
            ("public-m",),
        )
    assert other.value.code == "e2e_model_mismatch"


def test_aliases_never_stand_in_for_a_loaded_model() -> None:
    keys = _keys()
    opener = Opener(signing.from_text(keys.e2e_key))
    blob, nbytes = opener.seal_blob(_body(model="public-m"))
    opened = open_request(keys, blob, 0)
    with pytest.raises(E2EError) as unloaded:
        accept_e2e(
            "r1", opened, _headers(nbytes, model="public-m"), _trishool(), None, ("public-m",)
        )
    assert unloaded.value.code == "e2e_model_mismatch"


# v1.2 delta pieces: a sealed answer carries the model's reasoning and tool calls, as a plain one.
def _step(**fields: Any) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": None}]}


THINKING = [
    *sse(
        ROLE,
        _step(reasoning_content="Think "),
        _step(reasoning_content="hard."),
        delta("Hel"),
        delta("lo"),
        finish("stop"),
        usage(),
    )
]
CALL = {"index": 0, "id": "c1", "type": "function", "function": {"name": "f", "arguments": ""}}
TOOLS = [
    *sse(
        ROLE,
        _step(reasoning="Use f."),
        _step(tool_calls=[CALL]),
        _step(tool_calls=[{"index": 0, "function": {"arguments": '{"x":1}'}}]),
        finish("tool_calls"),
        usage(),
    )
]


async def _stream(rig: Any, parts: list[Any], **body: Any) -> tuple[Opener, list[dict[str, Any]]]:
    r: Rig = rig(Engine(parts=parts))
    opener = Opener(signing.from_text(r.keys.e2e_key))
    req = _accept(r.keys, opener, _body(stream=True, **body), stream=True)
    sink = Sink()
    await r.server.handle(req, sink)
    assert sink.types[-1] == "done"
    return opener, [json.loads(chunk["data"]) for chunk in sink.of("chunk")]


async def test_a_delta_stream_carries_reasoning_text_and_the_finish(rig: Any) -> None:
    opener, pieces = await _stream(rig, THINKING, e2e_delta=True)

    assert opener.open_stream(pieces) == [
        {"delta": {"reasoning_content": "Think "}},
        {"delta": {"reasoning_content": "hard."}},
        "Hel",
        "lo",
        {"delta": {}, "finish_reason": "stop"},
    ]
    assert opener.open_stream_end(pieces)["finish_reason"] == "stop"


async def test_a_delta_stream_carries_tool_calls_and_reasoning_under_the_engines_name(
    rig: Any,
) -> None:
    opener, pieces = await _stream(rig, TOOLS, e2e_delta=True)

    assert opener.open_stream(pieces) == [
        {"delta": {"reasoning": "Use f."}},
        {"delta": {"tool_calls": [CALL]}},
        {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"x":1}'}}]}},
        {"delta": {}, "finish_reason": "tool_calls"},
    ]


async def test_a_stream_that_did_not_ask_for_deltas_is_text_only_as_before(rig: Any) -> None:
    for asked in ({}, {"e2e_delta": False}):
        opener, pieces = await _stream(rig, THINKING, **asked)

        assert opener.open_stream(pieces) == ["Hel", "lo"]


def test_a_delta_piece_starts_with_a_byte_utf8_text_never_has() -> None:
    from trishool_miner.protocol.e2e import DELTA_MARK, delta_piece, read_piece

    plain = delta_piece({"delta": {"content": "ÿ"}, "finish_reason": "stop"})

    assert plain[:1] == DELTA_MARK == b"\xff"
    assert plain[1:] == b'{"delta":{"content":"\xc3\xbf"},"finish_reason":"stop"}'
    assert read_piece(plain) == {"delta": {"content": "ÿ"}, "finish_reason": "stop"}
    assert read_piece(b'{"delta":{}}') == '{"delta":{}}'
    with pytest.raises(UnicodeDecodeError):
        b"\xff".decode()


def test_a_non_bool_delta_ask_does_not_open() -> None:
    keys = _keys()
    opener = Opener(signing.from_text(keys.e2e_key))
    blob, _ = opener.seal_blob(_body(stream=True, e2e_delta="yes"))

    with pytest.raises(E2EError) as refused:
        open_request(keys, blob, 0)
    assert refused.value.code == "e2e_open_failed"


async def test_the_delta_ask_never_reaches_the_engine(rig: Any) -> None:
    r: Rig = rig(Engine(parts=THINKING))
    opener = Opener(signing.from_text(r.keys.e2e_key))
    req = _accept(r.keys, opener, _body(stream=True, e2e_delta=True), stream=True)
    await r.server.handle(req, Sink())

    assert "e2e_delta" not in r.engine.seen[0]


async def test_a_whole_sealed_answer_carries_reasoning_and_tool_calls(rig: Any) -> None:
    for parts, key, text in (
        (THINKING, "reasoning_content", "Think hard."),
        (TOOLS, "reasoning", "Use f."),
    ):
        r: Rig = rig(Engine(parts=parts))
        opener = Opener(signing.from_text(r.keys.e2e_key))
        req = _accept(r.keys, opener, _body())
        sink = Sink()
        await r.server.handle(req, sink)

        message = opener.open_answer(json.loads(sink.of("chunk")[0]["data"]))["choices"][0][
            "message"
        ]
        assert message[key] == text
    assert message["tool_calls"] == [{**CALL, "function": {"name": "f", "arguments": '{"x":1}'}}]


async def test_the_receipt_answer_hash_still_covers_text_and_tool_calls_only(rig: Any) -> None:
    from trishool_miner.protocol.receipt_v2 import AnswerHash

    want = AnswerHash()
    for event in (delta("Hel"), delta("lo")):
        want.add(event)
    for asked in ({}, {"e2e_delta": True}):
        r: Rig = rig(Engine(parts=THINKING))
        opener = Opener(signing.from_text(r.keys.e2e_key))
        blob, nbytes = opener.seal_blob(_body(stream=True, **asked))
        req = accept_e2e(
            "r1",
            open_request(r.keys, blob, 0),
            _headers(nbytes, stream=True),
            _trishool(),
            "served-m",
        )
        req.receipt_context = {"receipt_id": "rcpt-SEALED", "endpoint": "/v1/e2e/chat/completions"}
        sink = Sink()
        await r.server.handle(req, sink)

        assert sink.of("done")[0]["receipt"]["resp_sha256"] == want.hexdigest()


async def test_a_sealed_whole_answer_names_the_public_name(rig: Any) -> None:
    named = [*sse({**ROLE, "model": "served-m"}, delta("Hi"), finish("stop"), usage())]
    r: Rig = rig(Engine(parts=named))
    r.server.set_public_name("public-m")
    opener = Opener(signing.from_text(r.keys.e2e_key))
    blob, nbytes = opener.seal_blob(_body(model="public-m"))
    opened = open_request(r.keys, blob, 0)
    req = accept_e2e("r1", opened, _headers(nbytes, model="public-m"), _trishool(), "public-m")
    sink = Sink()

    await r.server.handle(req, sink)

    answer = opener.open_answer(json.loads(sink.of("chunk")[0]["data"]))
    assert answer["model"] == "public-m" and r.engine.seen[0]["model"] == "served-m"


EFFORT = {
    "served_model_name": "served-m",
    "reasoning_effort_map": {"low": "low", "medium": "high", "high": "max"},
    "reasoning_effort_default": "medium",
    "can_disable_thinking": False,
}


@pytest.mark.parametrize(
    ("asked", "engine_gets"),
    [
        ({}, "high"),
        ({"reasoning_effort": "low"}, "low"),
        ({"reasoning_effort": "medium"}, "high"),
        ({"reasoning": {"effort": "high"}}, "max"),
    ],
)
async def test_a_sealed_request_gets_the_releases_effort(
    rig: Any, asked: dict[str, Any], engine_gets: str
) -> None:
    r: Rig = rig(Engine(parts=GOOD), settings=EFFORT)
    req = _accept(r.keys, Opener(signing.from_text(r.keys.e2e_key)), _body(**asked))

    await r.server.handle(req, Sink())

    assert r.engine.seen[0]["reasoning_effort"] == engine_gets


@pytest.mark.parametrize(
    "asked",
    [
        {"reasoning_effort": "none"},
        {"reasoning_effort": "minimal"},
        {"chat_template_kwargs": {"enable_thinking": False}},
    ],
)
async def test_a_sealed_request_the_release_cant_serve_is_refused(
    rig: Any, asked: dict[str, Any]
) -> None:
    r: Rig = rig(Engine(parts=GOOD), settings=EFFORT)
    req = _accept(r.keys, Opener(signing.from_text(r.keys.e2e_key)), _body(**asked))
    sink = Sink()

    await r.server.handle(req, sink)

    assert sink.msgs == [("failed", {"request_id": "r1", "code": "invalid_input"})]
    assert r.engine.seen == []


async def test_a_plain_request_keeps_the_gateways_effort(rig: Any) -> None:
    r: Rig = rig(Engine(parts=GOOD), settings=EFFORT)

    await r.server.handle(make_req(params={"reasoning_effort": "high"}), Sink())
    await r.server.handle(make_req(params={}), Sink())

    assert r.engine.seen[0]["reasoning_effort"] == "high"
    assert "reasoning_effort" not in r.engine.seen[1]


async def test_a_release_without_effort_settings_leaves_a_sealed_request_alone(rig: Any) -> None:
    r: Rig = rig(Engine(parts=GOOD))
    req = _accept(r.keys, Opener(signing.from_text(r.keys.e2e_key)), _body(reasoning_effort="none"))

    await r.server.handle(req, Sink())

    assert r.engine.seen[0]["reasoning_effort"] == "none"


async def test_a_thinking_only_answer_counts_as_blank_sealed_or_plain(rig: Any) -> None:
    r: Rig = rig(
        Engine(parts=[*sse(ROLE, _step(reasoning_content="Hmm."), finish("stop"), usage())])
    )
    await r.server.handle(make_req(), Sink())
    req = _accept(r.keys, Opener(signing.from_text(r.keys.e2e_key)), _body())
    await r.server.handle(req, Sink())

    assert r.server.features.blank_replies == 2


THINKING_CUT = [*sse(ROLE, _step(reasoning_content="Hmm."), finish("length"), usage())]


@pytest.mark.parametrize("parts", [GOOD, TOOLS, THINKING_CUT])
async def test_an_answer_with_text_a_tool_call_or_cut_short_is_not_blank(
    rig: Any, parts: Any
) -> None:
    r: Rig = rig(Engine(parts=parts))
    await r.server.handle(make_req(), Sink())

    assert r.server.features.blank_replies == 0
