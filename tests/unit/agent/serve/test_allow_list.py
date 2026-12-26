"""The box's request allow-list (IH2): plain and sealed requests reach the engine with the
gateway's own fields and bounds, read from tests/vectors/request_allow_list_v1.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.serve.policy import (
    CustomerInputError,
    engine_stream_options,
    parse_request,
    safe_params,
)
from trishool_miner.agent.serve.sealed import accept_e2e
from trishool_miner.protocol import signing
from trishool_miner.protocol.e2e import Opener, open_request

from .conftest import ROLE, Engine, Rig, Sink, delta, finish, sse, usage

VECTOR = json.loads(
    (Path(__file__).parents[3] / "vectors" / "request_allow_list_v1.json").read_text()
)
BASE: dict[str, Any] = VECTOR["base_body"]
GOOD = [*sse(ROLE, delta("ok"), finish("stop"), usage())]
TRISHOOL = {"client_nonce": "n-1", "cache_salt": "platform-salt"}


def payload(body: dict[str, Any]) -> str:
    return json.dumps(BASE | body | {"trishool": TRISHOOL})


def engine_fields(body: dict[str, Any]) -> dict[str, Any]:
    return safe_params(parse_request("r1", payload(body)).params)


async def sealed_engine_body(
    rig: Any, body: dict[str, Any], resume: bool = False
) -> dict[str, Any]:
    r: Rig = rig(Engine(parts=GOOD))
    opener = Opener(signing.from_text(r.keys.e2e_key))
    sealed = BASE | {"model": "served-m"} | body
    blob, nbytes = opener.seal_blob(sealed)
    headers = {
        "model": "served-m",
        "max_tokens": 131072,
        "body_bytes": nbytes,
        "stream": bool(sealed.get("stream", False)),
        "path": "/v1/chat/completions",
    }
    req = accept_e2e("r1", open_request(r.keys, blob, 0), headers, TRISHOOL, "served-m")
    req.resume = resume
    await r.server.handle(req, Sink())
    return r.engine.seen[0]


@pytest.mark.parametrize("case", VECTOR["refused"], ids=lambda case: case["name"])
def test_refuses_what_the_gateway_refuses_as_the_customers_fault(case: dict[str, Any]) -> None:
    with pytest.raises(CustomerInputError) as refused:
        parse_request("r1", payload(case["body"]))

    assert refused.value.code == "invalid_input"


@pytest.mark.parametrize("case", VECTOR["accepted"], ids=lambda case: case["name"])
def test_accepts_what_the_gateway_accepts(case: dict[str, Any]) -> None:
    request = parse_request("r1", payload(case["body"]))

    assert set(safe_params(request.params)) <= set(VECTOR["engine_fields"])


@pytest.mark.parametrize(
    ("name", "value"), VECTOR["never_forwarded"].items(), ids=list(VECTOR["never_forwarded"])
)
async def test_a_sealed_request_never_carries_another_engine_field(
    rig: Any, name: str, value: Any
) -> None:
    engine = await sealed_engine_body(rig, {name: value})

    # The customer's value never arrives; the box may set the field itself (bad_words, B5).
    assert engine.get(name) != value


@pytest.mark.parametrize(
    ("name", "value"), VECTOR["never_forwarded"].items(), ids=list(VECTOR["never_forwarded"])
)
def test_a_plain_request_never_carries_another_engine_field(name: str, value: Any) -> None:
    assert name not in engine_fields({name: value})


async def test_the_sealed_tool_loop_reaches_the_engine_unchanged(rig: Any) -> None:
    loop = VECTOR["accepted"][0]["body"]

    engine = await sealed_engine_body(rig, loop | {"stream": True})

    assert engine["messages"] == loop["messages"]
    assert (engine["tools"], engine["tool_choice"], engine["parallel_tool_calls"]) == (
        loop["tools"],
        "auto",
        True,
    )


@pytest.mark.parametrize("choice", ["none", "auto", "required", {"type": "function"}])
def test_every_tool_choice_passes(choice: Any) -> None:
    assert engine_fields({"tool_choice": choice})["tool_choice"] == choice


def test_only_the_thinking_switches_reach_the_chat_template() -> None:
    kwargs = {"enable_thinking": False, "thinking_budget": 64, "max_thinking_tokens": 32}

    fields = engine_fields({"chat_template_kwargs": kwargs | {"tools_in_user_message": True}})

    assert fields["chat_template_kwargs"] == kwargs


def test_an_empty_chat_template_kwargs_is_left_out() -> None:
    assert "chat_template_kwargs" not in engine_fields({"chat_template_kwargs": {"x": 1}})


def test_stream_options_keep_only_usage_switches() -> None:
    request = parse_request(
        "r1", payload({"stream_options": {"continuous_usage_stats": True, "x": {"y": 1}}})
    )

    assert engine_stream_options(request.params) == {
        "continuous_usage_stats": True,
        "include_usage": True,
    }


def test_lax_values_reach_the_engine_as_numbers_and_bools() -> None:
    fields = engine_fields({"temperature": "0.5", "max_tokens": "64", "logprobs": "yes"})

    assert (fields["temperature"], fields["max_tokens"], fields["logprobs"]) == (0.5, 64, True)


def test_content_parts_lose_keys_the_engine_does_not_need() -> None:
    image = {"url": "data:image/png;base64,AAAA", "detail": "low", "extra": 1}
    parts = [
        {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}},
        {"type": "image_url", "image_url": image},
    ]

    request = parse_request("r1", payload({"messages": [{"role": "user", "content": parts}]}))

    assert request.messages[0]["content"] == [
        {"type": "text", "text": "hi"},
        {"type": "image_url", "image_url": {"url": image["url"], "detail": "low"}},
    ]


def test_the_customers_cache_salt_never_reaches_the_engine() -> None:
    assert "cache_salt" not in engine_fields({"cache_salt": "theirs"})
