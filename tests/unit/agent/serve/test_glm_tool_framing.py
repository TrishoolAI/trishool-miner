"""GLM tool-call framing the engine gets wrong, as the customer sees it, plain and sealed.

The fake engine replays what the engine's front end sends on a request that offers tools (one
chunk per step, with token ids). Two known engine faults: a literal `</tool_call>` inside an
argument makes its parser give up and send the call as plain text; a call the model opens before
closing its reasoning stays inside the reasoning. Every case runs on the plain stream, the sealed
stream and the sealed whole answer; a fix counts only when all three pass.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from trishool_miner.agent.serve.sealed import accept_e2e
from trishool_miner.protocol import signing
from trishool_miner.protocol.e2e import Opener, OpenerError, open_request

from .conftest import ROLE, Engine, Rig, Sink, make_req, sse, usage

# GLM-5.x dedicated token ids (tokenizer added tokens).
THINK_END = 154842
TOOL_OPEN = 154843
TOOL_CLOSE = 154844
KEY_OPEN, KEY_CLOSE, VALUE_OPEN, VALUE_CLOSE = 154847, 154848, 154849, 154850
OBSERVATION = 154829
WORD = 1000  # any ordinary token

TOOL_SPEC = [
    {"type": "function", "function": {"name": "write_file", "parameters": {}}},
    {"type": "function", "function": {"name": "read_file", "parameters": {}}},
]


def step(ids: list[int], **delta: Any) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": delta, "token_ids": ids, "finish_reason": None}]}


def end(reason: str) -> dict[str, Any]:
    return {
        "choices": [{"index": 0, "delta": {}, "token_ids": [OBSERVATION], "finish_reason": reason}]
    }


def call_delta(name: str, arguments: str, ids: list[int]) -> dict[str, Any]:
    call = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }
    return step(ids, tool_calls=[call])


# Partner 01: the engine held the call until the first `</tool_call>` (inside the content),
# failed to parse it and from then on sent everything as plain text, finish "stop".
CLOSER_IN_ARGUMENT = sse(
    ROLE,
    step([WORD], reasoning_content="Write the note."),
    step([THINK_END]),
    step([TOOL_OPEN]),
    step([WORD]),
    step([KEY_OPEN, WORD, KEY_CLOSE, VALUE_OPEN, WORD, VALUE_CLOSE]),
    step([KEY_OPEN, WORD, KEY_CLOSE, VALUE_OPEN, WORD]),
    step(
        [TOOL_CLOSE],
        content="write_file<arg_key>path</arg_key><arg_value>/app/note.md</arg_value>"
        "<arg_key>content</arg_key><arg_value>Close it with </tool_call>",
    ),
    step([WORD], content=" here."),
    step([VALUE_CLOSE], content="</arg_value>"),
    step([TOOL_CLOSE], content="</tool_call>"),
    end("stop"),
    usage(),
)
CLOSER_IN_ARGUMENT_WANT = {"path": "/app/note.md", "content": "Close it with </tool_call> here."}

# Partner 01, combined tag: `</arg_value></tool_call>` inside the content. The engine's parser
# took the first closer as the end of a complete call, emitted it with the content cut short and
# silently dropped the rest.
COMBINED_TAG_IN_ARGUMENT = sse(
    ROLE,
    step([THINK_END]),
    step([TOOL_OPEN]),
    step([WORD, KEY_OPEN, WORD, KEY_CLOSE, VALUE_OPEN, WORD, VALUE_CLOSE]),
    call_delta("write_file", '{"content": "a"}', [TOOL_CLOSE]),
    step([WORD]),
    step([VALUE_CLOSE]),
    step([TOOL_CLOSE]),
    end("tool_calls"),
    usage(),
)

# Partner 02: the model quoted `</think>` with ordinary tokens, then opened the call without
# closing its reasoning. The engine kept the call inside the reasoning, finish "stop".
CALL_INSIDE_REASONING = sse(
    ROLE,
    step([WORD], reasoning_content="Consider the literal tag "),
    step([WORD, WORD, WORD], reasoning_content="</think>"),
    step([WORD], reasoning_content=" first, then read the file."),
    step([TOOL_OPEN], reasoning_content="<tool_call>"),
    step([WORD], reasoning_content="read_file"),
    step([KEY_OPEN, WORD, KEY_CLOSE], reasoning_content="<arg_key>path</arg_key>"),
    step([VALUE_OPEN, WORD, VALUE_CLOSE], reasoning_content="<arg_value>parser.py</arg_value>"),
    step([TOOL_CLOSE], reasoning_content="</tool_call>"),
    end("stop"),
    usage(),
)

# Controls: an ordinary call, and text that merely mentions the tag (ordinary tokens).
PLAIN_CALL = sse(
    ROLE,
    step([WORD], reasoning_content="Read it."),
    step([THINK_END]),
    step([TOOL_OPEN]),
    step([WORD, KEY_OPEN, WORD, KEY_CLOSE, VALUE_OPEN, WORD, VALUE_CLOSE]),
    call_delta("read_file", '{"path": "parser.py"}', [TOOL_CLOSE]),
    end("tool_calls"),
    usage(),
)
TEXT_MENTIONS_TAG = sse(
    ROLE,
    step([THINK_END]),
    step([WORD, WORD], content="GLM wraps calls in "),
    step([WORD, WORD, WORD], content="<tool_call> tags."),
    end("stop"),
    usage(),
)

# The output limit ends the answer (finish "length"), with a complete call already made: while the
# model was writing a second one, or right after the first.
ONE_CALL = [
    ROLE,
    step([THINK_END]),
    step([TOOL_OPEN]),
    step([WORD, KEY_OPEN, WORD, KEY_CLOSE, VALUE_OPEN, WORD, VALUE_CLOSE]),
    call_delta("read_file", '{"path": "parser.py"}', [TOOL_CLOSE]),
]
SECOND_CALL_CUT = sse(
    *ONE_CALL,
    step([TOOL_OPEN]),
    step([WORD, KEY_OPEN, WORD]),
    step([WORD, WORD]),
    end("length"),
    usage(),
)
CUT_AFTER_A_CALL = sse(*ONE_CALL, end("length"), usage())
# The same limit inside the plain text the engine falls back to, and inside reasoning.
FALLBACK_CUT = sse(
    ROLE,
    step([THINK_END]),
    step([TOOL_OPEN]),
    step([WORD, KEY_OPEN, WORD, KEY_CLOSE, VALUE_OPEN, WORD]),
    step([TOOL_CLOSE], content="write_file<arg_key>content</arg_key><arg_value>Use </tool_call>"),
    step([WORD], content=" and"),
    end("length"),
    usage(),
)
CALL_IN_REASONING_THEN_CUT = sse(
    ROLE,
    step([TOOL_OPEN], reasoning_content="<tool_call>"),
    step([WORD], reasoning_content="read_file"),
    step([KEY_OPEN, WORD, KEY_CLOSE], reasoning_content="<arg_key>path</arg_key>"),
    step([VALUE_OPEN, WORD, VALUE_CLOSE], reasoning_content="<arg_value>parser.py</arg_value>"),
    step([TOOL_CLOSE], reasoning_content="</tool_call>"),
    end("length"),
    usage(),
)


GLM_RELEASE = {"served_model_name": "served-m", "tool_call_parser": "glm47"}


async def _run(
    rig: Any, parts: list[bytes], mode: str, settings: dict[str, Any] = GLM_RELEASE
) -> dict[str, Any]:
    """The answer as the customer reads it: text, reasoning, calls, finish reason, receipt."""
    r: Rig = rig(Engine(parts=parts), settings=dict(settings))
    sink = Sink()
    if mode == "plain":
        await r.server.handle(make_req(params={"temperature": 0.2, "tools": TOOL_SPEC}), sink)
        deltas = [
            (choice.get("delta") or {}, choice.get("finish_reason"))
            for event in sink.events
            for choice in event.get("choices") or []
        ]
    else:
        opener = Opener(signing.from_text(r.keys.e2e_key))
        streamed = mode == "sealed-stream"
        body: dict[str, Any] = {
            "model": "served-m",
            "messages": [{"role": "user", "content": "go"}],
            "tools": TOOL_SPEC,
        }
        if streamed:
            body.update(stream=True, e2e_delta=True)
        blob, nbytes = opener.seal_blob(body)
        headers = {
            "model": "served-m",
            "max_tokens": 64,
            "body_bytes": nbytes,
            "stream": streamed,
            "path": "/v1/chat/completions",
        }
        trishool = {"client_nonce": "n-1", "cache_salt": "s"}
        req = accept_e2e("r1", open_request(r.keys, blob, 0), headers, trishool, "served-m")
        await r.server.handle(req, sink)
        if streamed:
            pieces = [json.loads(chunk["data"]) for chunk in sink.of("chunk")]
            try:
                opened = opener.open_stream(pieces)
            except OpenerError:
                opened = []  # no sealed end: the customer's client reports the answer failed
            deltas = [
                ({"content": piece}, None)
                if isinstance(piece, str)
                else (piece.get("delta") or {}, piece.get("finish_reason"))
                for piece in opened
            ]
        elif sink.of("chunk"):
            choice = opener.open_answer(json.loads(sink.of("chunk")[0]["data"]))["choices"][0]
            deltas = [(choice["message"], choice["finish_reason"])]
        else:
            deltas = []  # nothing sealed was sent: the answer failed
    return _read(deltas, sink)


def _read(deltas: list[tuple[dict[str, Any], str | None]], sink: Sink) -> dict[str, Any]:
    text, reasoning, finish = "", "", None
    calls: dict[int, dict[str, str]] = {}
    for delta, reason in deltas:
        text += delta.get("content") or ""
        reasoning += delta.get("reasoning_content") or delta.get("reasoning") or ""
        for call in delta.get("tool_calls") or []:
            merged = calls.setdefault(call.get("index", 0), {"name": "", "arguments": ""})
            function = call.get("function") or {}
            merged["name"] += function.get("name") or ""
            merged["arguments"] += function.get("arguments") or ""
        finish = reason or finish
    done = sink.of("done")
    return {
        "text": text,
        "reasoning": reasoning,
        "calls": [calls[index] for index in sorted(calls)],
        "finish": finish,
        "receipt": done[0]["receipt"] if done else {},
    }


MODES = ["plain", "sealed-stream", "sealed-whole"]


@pytest.mark.parametrize("mode", MODES)
async def test_a_closing_tag_inside_an_argument_still_gives_one_structured_call(
    rig: Any, mode: str
) -> None:
    answer = await _run(rig, CLOSER_IN_ARGUMENT, mode)

    assert answer["text"] == ""
    assert [call["name"] for call in answer["calls"]] == ["write_file"]
    assert json.loads(answer["calls"][0]["arguments"]) == CLOSER_IN_ARGUMENT_WANT
    assert answer["finish"] == "tool_calls"


@pytest.mark.parametrize("mode", MODES)
async def test_a_call_the_engine_cut_at_a_closing_tag_inside_its_argument_is_never_delivered(
    rig: Any, mode: str
) -> None:
    """Steps after a call's closer that are not another call mean the framing was unclear: the
    answer ends interrupted (the customer gets an explicit error), never a call cut short."""
    answer = await _run(rig, COMBINED_TAG_IN_ARGUMENT, mode)

    assert answer["calls"] == []
    assert answer["receipt"]["outcome"] == "interrupted"


@pytest.mark.parametrize("mode", MODES)
async def test_a_call_opened_inside_reasoning_reaches_the_customer_as_a_call(
    rig: Any, mode: str
) -> None:
    answer = await _run(rig, CALL_INSIDE_REASONING, mode)

    assert answer["text"] == ""
    assert "<tool_call>" not in answer["reasoning"]
    assert [call["name"] for call in answer["calls"]] == ["read_file"]
    assert json.loads(answer["calls"][0]["arguments"]) == {"path": "parser.py"}
    assert answer["finish"] == "tool_calls"


@pytest.mark.parametrize("mode", MODES)
async def test_an_ordinary_call_is_unchanged(rig: Any, mode: str) -> None:
    answer = await _run(rig, PLAIN_CALL, mode)

    assert answer["text"] == ""
    assert answer["calls"] == [{"name": "read_file", "arguments": '{"path": "parser.py"}'}]
    assert answer["finish"] == "tool_calls"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "parts",
    [SECOND_CALL_CUT, CUT_AFTER_A_CALL, CALL_IN_REASONING_THEN_CUT],
    ids=["in_a_second_call", "right_after_the_call", "right_after_a_call_in_reasoning"],
)
async def test_an_answer_cut_by_the_output_limit_keeps_its_whole_calls_and_says_length(
    rig: Any, mode: str, parts: list[bytes]
) -> None:
    """The limit is no unclear framing: the calls made so far arrive and the cut isn't hidden."""
    answer = await _run(rig, parts, mode)

    assert answer["calls"][0]["name"] == "read_file"
    assert json.loads(answer["calls"][0]["arguments"]) == {"path": "parser.py"}
    assert len(answer["calls"]) == 1
    assert answer["finish"] == "length"
    assert answer["receipt"]["outcome"] == "completed"


@pytest.mark.parametrize("mode", MODES)
async def test_a_call_the_limit_cut_in_the_engines_plain_text_stays_that_text(
    rig: Any, mode: str
) -> None:
    """Never a call from half its arguments: the customer gets what the engine sent, as without
    the guard, and the finish says why it stops."""
    answer = await _run(rig, FALLBACK_CUT, mode)

    assert answer["calls"] == []
    assert answer["text"] == ("write_file<arg_key>content</arg_key><arg_value>Use </tool_call> and")
    assert answer["finish"] == "length"
    assert answer["receipt"]["outcome"] == "completed"


@pytest.mark.parametrize("mode", MODES)
async def test_text_that_only_mentions_the_tag_stays_text(rig: Any, mode: str) -> None:
    answer = await _run(rig, TEXT_MENTIONS_TAG, mode)

    assert answer["text"] == "GLM wraps calls in <tool_call> tags."
    assert answer["calls"] == []
    assert answer["finish"] == "stop"


@pytest.mark.parametrize("mode", MODES)
async def test_a_release_with_another_tool_parser_is_left_alone(rig: Any, mode: str) -> None:
    other = {"served_model_name": "served-m", "tool_call_parser": "hermes"}

    answer = await _run(rig, CALL_INSIDE_REASONING, mode, settings=other)

    assert answer["calls"] == []
    assert "<tool_call>" in answer["reasoning"]
