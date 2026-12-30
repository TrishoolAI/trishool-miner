from __future__ import annotations

import json
from typing import Any

import pytest

from trishool_miner.agent.interfaces import PrefixCut
from trishool_miner.agent.serve.policy import (
    BadRequestError,
    box_effort,
    engine_stream_options,
    keep_quoted_think,
    parse_request,
    safe_params,
    tool_markup_guard,
)


def payload(**overrides: Any) -> str:
    body: dict[str, Any] = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.7,
        "stream": False,
        "trishool": {"client_nonce": "n-1", "cache_salt": "salt-1"},
    }
    return json.dumps(body | overrides)


def test_reads_the_customer_body_and_the_platform_extension() -> None:
    request = parse_request("r-1", payload())

    assert request.request_id == "r-1"
    assert request.client_nonce == "n-1"
    assert request.cache_salt == "salt-1"
    assert request.messages == [{"role": "user", "content": "hi"}]
    assert request.params == {"model": "m", "temperature": 0.7, "stream": False}


def test_the_extension_never_stays_in_the_params() -> None:
    assert "trishool" not in parse_request("r-1", payload()).params


def test_client_nonce_is_optional() -> None:
    request = parse_request("r-1", payload(trishool={"cache_salt": "salt-1"}))

    assert request.client_nonce is None


def test_customer_cache_salt_stays_out_of_the_platform_salt() -> None:
    request = parse_request("r-1", payload(cache_salt="from-the-customer"))

    assert request.cache_salt == "salt-1"
    assert "cache_salt" not in request.params


def test_stream_options_keep_continuous_usage_and_add_include_usage() -> None:
    request = parse_request("r-1", payload(stream_options={"continuous_usage_stats": True}))

    assert engine_stream_options(request.params) == {
        "continuous_usage_stats": True,
        "include_usage": True,
    }


def test_the_engine_is_always_asked_for_usage_even_when_the_customer_turns_it_off() -> None:
    """M2: the box signs token counts, so vLLM must always send them. A sealed body is never
    rewritten by the platform, so the box forces it itself."""
    request = parse_request(
        "r-1", payload(stream_options={"include_usage": False, "continuous_usage_stats": True})
    )

    assert engine_stream_options(request.params) == {
        "include_usage": True,
        "continuous_usage_stats": True,
    }


@pytest.mark.parametrize(
    "options",
    [None, {}, {"include_usage": False}, {"continuous_usage_stats": False}],
)
def test_a_sealed_request_always_gets_running_usage(options: dict[str, bool] | None) -> None:
    """A cut sealed answer is billed from the running usage: the platform can't count its text,
    and can't add the switch to a sealed body."""
    body = {} if options is None else {"stream_options": options}
    request = parse_request("r-1", payload(**body))

    assert engine_stream_options(request.params, sealed=True) == {
        "include_usage": True,
        "continuous_usage_stats": True,
    }


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "[]",
        json.dumps({"messages": []}),
        payload(trishool={"tier": "blue", "cache_salt": "salt-1"}),
        payload(trishool={"tier": "gold", "cache_salt": "salt-1"}),
        payload(trishool={"extra": 1, "cache_salt": "salt-1"}),
        payload(trishool={}),
        payload(trishool={"cache_salt": ""}),
        payload(
            trishool={
                "cache_salt": "salt-1",
                "prefix": [{"fp": "ZZ", "msg": 0, "end": 1}],
            }
        ),
        payload(
            trishool={
                "cache_salt": "salt-1",
                "prefix": [{"fp": "ab" * 16, "msg": 0, "end": 1}] * 17,
            }
        ),
        payload(stream_options="yes"),
        payload(messages="hi"),
        payload(messages=["hi"]),
    ],
)
def test_refuses_a_payload_that_is_not_a_chat_request(bad: str) -> None:
    with pytest.raises(BadRequestError):
        parse_request("r-1", bad)


def test_prefix_is_kept_for_the_cache_map() -> None:
    fp = "ab" * 16
    request = parse_request(
        "r-1",
        payload(
            trishool={
                "cache_salt": "salt-1",
                "prefix": [{"fp": fp, "msg": 0, "end": 2}],
            }
        ),
    )

    assert request.prefix == (PrefixCut(fp, 0, 2),)
    assert "prefix" not in request.params


def test_customer_fields_are_forwarded_and_engine_internals_are_not() -> None:
    request = parse_request(
        "r-1",
        payload(
            user="bob",
            chat_template_kwargs={"enable_thinking": False},
            parallel_tool_calls=True,
            reasoning_effort="low",
            logit_bias={"1": 5},
            chat_template="hidden.jinja",
            kv_transfer_params={"from": "x"},
            priority=3,
            request_id="nope",
            mm_processor_kwargs={"image": 1},
            model="evil",
        ),
    )

    forwarded = safe_params(request.params)
    assert "user" not in forwarded  # checked (at most 256 characters), as at the gateway
    assert forwarded["chat_template_kwargs"] == {"enable_thinking": False}
    assert forwarded["parallel_tool_calls"] is True
    assert forwarded["reasoning_effort"] == "low"
    assert forwarded["logit_bias"] == {"1": 5}
    for key in (
        "chat_template",
        "kv_transfer_params",
        "priority",
        "request_id",
        "mm_processor_kwargs",
        "n",
        "model",
        "cache_salt",
    ):
        assert key not in forwarded


WEATHER = {"type": "function", "function": {"name": "get_weather", "parameters": {}}}


# B5 (13 Dec): with no tools on offer, Qwen3.8 sometimes writes an invented <tool_call> after
# </think>; vLLM's tool parser strips it and the customer gets an empty answer. The box bars the
# marker, so the model writes its answer as text.
@pytest.mark.parametrize(
    "params",
    [{}, {"tools": []}, {"tools": [WEATHER], "tool_choice": "none"}],
    ids=["no tools", "empty tools", "tools with tool_choice none"],
)
def test_a_request_offering_no_tools_may_not_open_a_tool_call(params: dict[str, Any]) -> None:
    assert tool_markup_guard(params) == {"bad_words": ["<tool_call>"]}


@pytest.mark.parametrize(
    "params",
    [
        {"tools": [WEATHER]},
        {"tools": [WEATHER], "tool_choice": "auto"},
        {"tools": [WEATHER], "tool_choice": "required"},
        {"tools": [WEATHER], "tool_choice": {"type": "function", "function": {"name": "w"}}},
    ],
    ids=["absent", "auto", "required", "named"],
)
def test_a_request_offering_tools_is_left_free_to_call_them(params: dict[str, Any]) -> None:
    assert tool_markup_guard(params) == {}


QUOTES = "Models wrap reasoning as <think>notes</think> and then answer."


def test_an_earlier_answer_quoting_think_tags_is_kept_whole() -> None:
    messages = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": QUOTES},
        {"role": "user", "content": "b"},
    ]

    kept = keep_quoted_think(messages)

    assert kept[1] == {
        "role": "assistant",
        "content": QUOTES,
        "reasoning_content": "",
        "reasoning": "",
    }
    assert kept[0] is messages[0] and kept[2] is messages[2]


def test_an_echoed_inline_reasoning_answer_is_split_at_its_first_close() -> None:
    answer = "<think>plan</think>Answer quoting </think> literally."
    messages = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": "b"},
    ]

    kept = keep_quoted_think(messages)

    assert kept[1] == {
        "role": "assistant",
        "content": "Answer quoting </think> literally.",
        "reasoning_content": "plan",
        "reasoning": "plan",
    }


@pytest.mark.parametrize(
    "message",
    [
        {"role": "assistant", "content": "no tags here"},
        {"role": "assistant", "content": QUOTES, "reasoning_content": "x", "reasoning": "x"},
        {"role": "assistant", "content": None, "tool_calls": []},
        {"role": "user", "content": QUOTES},
        {"role": "tool", "content": QUOTES, "tool_call_id": "c1"},
    ],
)
def test_other_messages_reach_the_engine_unchanged(message: dict[str, Any]) -> None:
    messages = [{"role": "user", "content": "a"}, message, {"role": "user", "content": "b"}]

    assert keep_quoted_think(messages)[1] is message


@pytest.mark.parametrize("sent", ["reasoning_content", "reasoning"])
def test_a_clients_own_reasoning_reaches_the_engine_under_both_names(sent: str) -> None:
    """vLLM's Python front end reads only `reasoning`, its Rust one either name (29 Dec)."""
    answer = {"role": "assistant", "content": QUOTES, sent: "kept as sent"}
    messages = [{"role": "user", "content": "a"}, answer, {"role": "user", "content": "b"}]

    kept = keep_quoted_think(messages)[1]

    assert kept == answer | {"reasoning_content": "kept as sent", "reasoning": "kept as sent"}


def test_a_resumed_final_answer_is_left_as_sent() -> None:
    messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": QUOTES}]

    assert keep_quoted_think(messages, resuming=True)[1] is messages[1]
    assert keep_quoted_think(messages)[1]["reasoning_content"] == ""


def test_an_earlier_answer_in_text_parts_quoting_think_tags_is_kept_whole() -> None:
    answer = {"role": "assistant", "content": [{"type": "text", "text": QUOTES}]}
    messages = [{"role": "user", "content": "a"}, answer, {"role": "user", "content": "b"}]

    assert keep_quoted_think(messages)[1] == answer | {"reasoning_content": "", "reasoning": ""}


def test_box_effort_changes_nothing_for_a_release_without_effort_settings() -> None:
    assert box_effort({"reasoning_effort": "none"}, {"served_model_name": "m"}) == {}


def test_box_effort_passes_none_through_where_thinking_can_stop() -> None:
    settings = {"reasoning_effort_default": "medium", "can_disable_thinking": True}

    assert box_effort({"reasoning_effort": "none"}, settings) == {}
    assert box_effort({}, settings) == {"reasoning_effort": "medium"}
