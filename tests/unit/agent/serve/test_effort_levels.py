"""Reasoning effort levels (box_protocol_v1.md "Reasoning effort levels", 30 Dec): the platform
sends a sealed request the levels its model takes; a level outside them is failed
reasoning_effort_disabled naming the level and its field, never reaching the engine. max is a
known level; with no list sent it is invalid_input, as before."""

from __future__ import annotations

from typing import Any

import pytest

from trishool_miner.agent.serve.policy import (
    CustomerInputError,
    EffortDisabledError,
    disabled_effort,
)
from trishool_miner.agent.serve.sealed import accept_e2e
from trishool_miner.protocol import messages, signing
from trishool_miner.protocol.e2e import Opener, open_request
from trishool_miner.protocol.errors import ProtocolError

from .conftest import Engine, Rig, Sink
from .test_allow_list import BASE, GOOD, TRISHOOL

GLM54 = {
    "served_model_name": "served-m",
    "reasoning_effort_map": {"low": "low", "medium": "high", "high": "max"},
    "reasoning_effort_default": "medium",
    "can_disable_thinking": False,
}
ALLOWED = ("low", "medium", "high")


async def sealed(
    rig: Any, body: dict[str, Any], allowed: tuple[str, ...] | None, settings: dict[str, Any]
) -> tuple[Rig, Sink]:
    r: Rig = rig(Engine(parts=GOOD), settings=settings)
    opener = Opener(signing.from_text(r.keys.e2e_key))
    blob, nbytes = opener.seal_blob(BASE | {"model": "served-m"} | body)
    headers = {
        "model": "served-m",
        "max_tokens": 131072,
        "body_bytes": nbytes,
        "stream": False,
        "path": "/v1/chat/completions",
    }
    req = accept_e2e("r1", open_request(r.keys, blob, 0), headers, TRISHOOL, "served-m")
    req.reasoning_efforts = allowed
    sink = Sink()
    await r.server.handle(req, sink)
    return r, sink


@pytest.mark.parametrize(
    ("body", "param"),
    [
        ({"reasoning_effort": "max"}, "reasoning_effort"),
        ({"reasoning": {"effort": "max"}}, "reasoning.effort"),
    ],
)
async def test_sealed_max_is_failed_disabled_naming_level_and_field(
    rig: Any, body: dict[str, Any], param: str
) -> None:
    r, sink = await sealed(rig, body, ALLOWED, GLM54)

    assert r.engine.seen == []
    assert sink.of("failed") == [
        {
            "request_id": "r1",
            "code": "reasoning_effort_disabled",
            "effort": "max",
            "effort_param": param,
        }
    ]


async def test_a_level_staff_left_out_is_disabled_too(rig: Any) -> None:
    r, sink = await sealed(rig, {"reasoning_effort": "high"}, ("low", "medium"), GLM54)

    assert r.engine.seen == []
    assert [failed["effort"] for failed in sink.of("failed")] == ["high"]


async def test_an_allowed_level_reaches_the_engine_through_the_map(rig: Any) -> None:
    r, sink = await sealed(rig, {"reasoning_effort": "low"}, ALLOWED, GLM54)

    assert sink.of("failed") == []
    assert r.engine.seen[0]["reasoning_effort"] == "low"


async def test_none_on_a_model_that_always_thinks_keeps_invalid_input(rig: Any) -> None:
    _, sink = await sealed(rig, {"reasoning_effort": "none"}, ("none", *ALLOWED), GLM54)

    assert [failed["code"] for failed in sink.of("failed")] == ["invalid_input"]


async def test_the_list_never_adds_a_level_the_box_cannot_map(rig: Any) -> None:
    """The release's map stays the floor: a list naming max cannot serve it on a map without max."""
    r, sink = await sealed(rig, {"reasoning_effort": "max"}, (*ALLOWED, "max"), GLM54)

    assert r.engine.seen == []
    assert [failed["code"] for failed in sink.of("failed")] == ["invalid_input"]


async def test_max_with_no_list_sent_stays_invalid_input(rig: Any) -> None:
    r, sink = await sealed(rig, {"reasoning_effort": "max"}, None, GLM54)

    assert r.engine.seen == []
    assert [failed["code"] for failed in sink.of("failed")] == ["invalid_input"]


async def test_no_level_named_passes_whatever_the_list(rig: Any) -> None:
    r, sink = await sealed(rig, {}, (), GLM54)

    assert sink.of("failed") == []
    assert r.engine.seen[0]["reasoning_effort"] == "high"


def test_the_check_reads_the_list_on_each_request() -> None:
    settings = {"served_model_name": "m"}

    disabled_effort({"reasoning_effort": "max"}, settings, ("low", "max"))
    with pytest.raises(EffortDisabledError):
        disabled_effort({"reasoning_effort": "max"}, settings, ("low",))
    with pytest.raises(CustomerInputError):
        disabled_effort({"reasoning_effort": "max"}, settings, None)


@pytest.mark.parametrize(
    "body",
    [
        {
            "request_id": "r",
            "code": "invalid_input",
            "effort": "max",
            "effort_param": "reasoning_effort",
        },
        {"request_id": "r", "code": "reasoning_effort_disabled"},
        {
            "request_id": "r",
            "code": "reasoning_effort_disabled",
            "effort": "huge",
            "effort_param": "reasoning_effort",
        },
        {
            "request_id": "r",
            "code": "reasoning_effort_disabled",
            "effort": "max",
            "effort_param": "effort",
        },
    ],
    ids=["beside another code", "missing", "unknown level", "unknown field"],
)
def test_a_failed_names_the_level_only_beside_its_code(body: dict[str, Any]) -> None:
    with pytest.raises(ProtocolError):
        messages.check_body("failed", body)


@pytest.mark.parametrize("levels", [["low", "huge"], ["low", "low"]], ids=["unknown", "repeated"])
def test_an_e2e_request_list_of_unknown_or_repeated_levels_is_refused(levels: list[str]) -> None:
    body = {
        "request_id": "r",
        "blob": "",
        "headers": {},
        "trishool": {},
        "reasoning_efforts": levels,
    }

    with pytest.raises(ProtocolError):
        messages.check_body("e2e_request", body)
