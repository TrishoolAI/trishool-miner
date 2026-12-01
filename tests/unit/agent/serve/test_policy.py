from __future__ import annotations

import json
from typing import Any

import pytest

from trishool_miner.agent.serve.policy import BadRequestError, parse_request


def payload(**overrides: Any) -> str:
    body: dict[str, Any] = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.7,
        "stream": False,
        "trishool": {"tier": "red", "client_nonce": "n-1"},
    }
    return json.dumps(body | overrides)


def test_reads_the_customer_body_and_the_platform_extension() -> None:
    request = parse_request("r-1", payload())

    assert request.request_id == "r-1"
    assert request.tier == "red" and request.client_nonce == "n-1"
    assert request.messages == [{"role": "user", "content": "hi"}]
    assert request.params == {"model": "m", "temperature": 0.7, "stream": False}


def test_the_extension_never_stays_in_the_params() -> None:
    assert "trishool" not in parse_request("r-1", payload()).params


def test_client_nonce_is_optional() -> None:
    request = parse_request("r-1", payload(trishool={"tier": "blue"}))

    assert request.client_nonce is None


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "[]",
        json.dumps({"messages": []}),
        payload(trishool={"tier": "gold"}),
        payload(trishool={"tier": "blue", "extra": 1}),
        payload(messages="hi"),
        payload(messages=["hi"]),
    ],
)
def test_refuses_a_payload_that_is_not_a_chat_request_with_a_tier(bad: str) -> None:
    with pytest.raises(BadRequestError):
        parse_request("r-1", bad)
