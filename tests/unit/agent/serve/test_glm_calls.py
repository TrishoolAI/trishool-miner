"""The GLM call reader and guard: framing rules, split chunks, and when it refuses to guess."""

from __future__ import annotations

import json
from typing import Any

import pytest

from trishool_miner.agent.serve.glm_calls import (
    CallGuard,
    UnclearCallsError,
    read_calls,
    wants_guard,
)

SCHEMAS = {
    "write_file": {"path": {"type": "string"}, "content": {"type": "string"}},
    "wait": {"seconds": {"type": "integer"}, "note": {"type": "string"}},
}
TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": {"properties": props}}}
    for name, props in SCHEMAS.items()
]


def call(name: str, *pairs: tuple[str, str]) -> str:
    args = "".join(f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in pairs)
    return f"<tool_call>{name}{args}</tool_call>"


@pytest.mark.parametrize(
    "content",
    [
        "Close it with </tool_call> here.",
        "a</arg_value></tool_call>b",
        "x</arg_value>\n</tool_call>\ny",
        "",
    ],
)
def test_a_value_keeps_closing_tags_that_do_not_end_the_call(content: str) -> None:
    text = call("write_file", ("path", "/a.md"), ("content", content))

    assert read_calls(text, SCHEMAS) == [("write_file", {"path": "/a.md", "content": content})]


def test_two_calls_and_typed_arguments() -> None:
    text = call("wait", ("seconds", "5"), ("note", "5")) + "\n" + call("wait", ("seconds", "null"))

    assert read_calls(text, SCHEMAS) == [
        ("wait", {"seconds": 5, "note": "5"}),
        ("wait", {"seconds": None}),
    ]


@pytest.mark.parametrize(
    "text",
    [
        call("rm_rf", ("path", "/")),  # a tool the request did not offer
        call("write_file", ("path", "/a")) + " and some text",
        "<tool_call>write_file<arg_key>path</arg_key><arg_value>/a",
        "write_file<arg_key>path</arg_key><arg_value>/a</arg_value></tool_call>",
        "",
    ],
)
def test_framing_that_does_not_read_as_calls_only_is_refused(text: str) -> None:
    with pytest.raises(UnclearCallsError):
        read_calls(text, SCHEMAS)


def test_the_guard_runs_only_for_glm_parsers_on_requests_offering_tools() -> None:
    glm = {"tool_call_parser": "glm47"}

    assert wants_guard({"tools": TOOLS}, glm)
    assert not wants_guard({"tools": TOOLS, "tool_choice": "none"}, glm)
    assert not wants_guard({}, glm)
    assert not wants_guard({"tools": TOOLS}, {"tool_call_parser": "hermes"})


def event(finish: str | None = None, **delta: Any) -> dict[str, Any]:
    return {"id": "c1", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def run(guard: CallGuard, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [out for item in events for out in guard.feed(item, 1)]


def merged(out: list[dict[str, Any]]) -> dict[str, Any]:
    text, reasoning, calls, finish = "", "", [], None
    for item in out:
        choice = item["choices"][0]
        text += choice["delta"].get("content") or ""
        reasoning += choice["delta"].get("reasoning_content") or ""
        calls += choice["delta"].get("tool_calls") or []
        finish = choice["finish_reason"] or finish
    return {"text": text, "reasoning": reasoning, "calls": calls, "finish": finish}


FALLBACK = call("write_file", ("path", "/a.md"), ("content", "end </tool_call> mid"))[
    len("<tool_call>") :
]


@pytest.mark.parametrize("cut", range(1, len(FALLBACK)))
def test_the_engines_text_fallback_reads_the_same_wherever_its_chunks_split(cut: int) -> None:
    pieces = [FALLBACK[:cut], FALLBACK[cut:]]

    out = merged(run(CallGuard(TOOLS), [event(content=p) for p in pieces] + [event("stop")]))

    assert out["text"] == ""
    assert json.loads(out["calls"][0]["function"]["arguments"]) == {
        "path": "/a.md",
        "content": "end </tool_call> mid",
    }
    assert out["finish"] == "tool_calls"


def test_reasoning_that_mentions_the_tag_is_sent_in_order_when_an_answer_follows() -> None:
    events = [
        event(reasoning_content="Use <tool_call> tags"),
        event(reasoning_content=" later."),
        event(content="Done."),
        event("stop"),
    ]

    out = run(CallGuard(TOOLS), events)

    assert [list(item["choices"][0]["delta"].items()) for item in out[:3]] == [
        [("reasoning_content", "Use ")],
        [("reasoning_content", "<tool_call> tags later.")],
        [("content", "Done.")],
    ]
    assert merged(out)["finish"] == "stop"


def test_one_whitespace_step_after_a_call_is_not_unclear() -> None:
    guard = CallGuard(TOOLS)
    engine_call = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "wait", "arguments": '{"seconds": 1}'},
    }
    events = [event(tool_calls=[engine_call]), event(), event("tool_calls")]

    out = merged(run(guard, events))

    assert [c["function"]["name"] for c in out["calls"]] == ["wait"]
    assert out["finish"] == "tool_calls"
