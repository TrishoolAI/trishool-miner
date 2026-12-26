"""Resuming a cut answer (box_protocol_v1.md "Resuming an answer"): the engine gets
continue_final_message only on a request the platform marked resume, plain or sealed."""

from __future__ import annotations

from typing import Any

import pytest

from trishool_miner.agent.serve.policy import CustomerInputError, parse_request

from .conftest import Engine, Rig, Sink
from .test_allow_list import BASE, GOOD, VECTOR, payload, sealed_engine_body

RESUME: dict[str, Any] = VECTOR["resume"]


async def plain_engine_body(rig: Any, body: dict[str, Any], resume: bool) -> dict[str, Any]:
    r: Rig = rig(Engine(parts=GOOD))
    req = parse_request("r1", payload(body))
    req.resume = resume
    await r.server.handle(req, Sink())
    return r.engine.seen[0]


async def test_a_request_marked_resume_gives_the_engine_both_options(rig: Any) -> None:
    engine = await plain_engine_body(rig, RESUME["body"], resume=True)

    assert {name: engine.get(name) for name in RESUME["engine_gets"]} == RESUME["engine_gets"]
    assert engine["messages"][-1]["role"] == "assistant"


async def test_a_request_not_marked_resume_drops_both_options(rig: Any) -> None:
    engine = await plain_engine_body(rig, RESUME["body"], resume=False)

    assert "continue_final_message" not in engine
    assert "add_generation_prompt" not in engine


async def test_a_sealed_request_marked_resume_gives_the_engine_both_options(rig: Any) -> None:
    engine = await sealed_engine_body(rig, RESUME["body"], resume=True)

    assert {name: engine.get(name) for name in RESUME["engine_gets"]} == RESUME["engine_gets"]


async def test_a_sealed_request_not_marked_resume_drops_both_options(rig: Any) -> None:
    engine = await sealed_engine_body(rig, RESUME["body"])

    assert "continue_final_message" not in engine


@pytest.mark.parametrize(
    "body",
    [
        {"messages": [{"role": "user", "content": "hi"}], "continue_final_message": True},
        {**RESUME["body"], "add_generation_prompt": True},
    ],
    ids=["last message not the assistant's", "generation prompt with a resume"],
)
async def test_a_wrong_resume_is_the_customers_fault(rig: Any, body: dict[str, Any]) -> None:
    r: Rig = rig(Engine(parts=GOOD))
    req = parse_request("r1", payload(body))
    req.resume = True
    sink = Sink()

    await r.server.handle(req, sink)

    assert r.engine.seen == []
    assert [failed["code"] for failed in sink.of("failed")] == ["invalid_input"]


def test_a_resume_option_that_is_not_a_boolean_is_refused() -> None:
    with pytest.raises(CustomerInputError):
        parse_request("r1", payload({"continue_final_message": "maybe"}))


def test_base_body_is_not_a_resume() -> None:
    assert "continue_final_message" not in BASE
