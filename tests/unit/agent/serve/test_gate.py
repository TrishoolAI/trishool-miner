"""The request gate (box_protocol_v1.md "Request gate"): the model's rules, sent with every
request, checked the same way on plain and sealed bodies, read from
tests/vectors/request_gate_v1.json (committed identically in the platform repo).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.serve import gate
from trishool_miner.agent.serve.allow_list import MAX_OUTPUT_TOKENS

VECTOR = json.loads((Path(__file__).parents[3] / "vectors" / "request_gate_v1.json").read_text())
CASES = VECTOR["cases"]


def run(rules: dict[str, Any] | None, body: dict[str, Any]) -> dict[str, Any]:
    params = {key: value for key, value in body.items() if key != "messages"}
    try:
        rewrites = gate.check(params, body["messages"], gate.read_rules(rules))
    except gate.GateRefusedError as refused:
        return {"refuse": refused.fields()}
    return {"rewrite": rewrites} if rewrites else {"pass": {}}


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_every_vector_case(case: dict[str, Any]) -> None:
    assert run(case["rules"], case["body"]) == case["box"]


REFUSED = [c for c in CASES if "refuse" in c["box"]]


def test_the_vector_names_every_rule_the_gate_refuses() -> None:
    assert set(VECTOR["refusals"]) == gate.RULES


@pytest.mark.parametrize("case", REFUSED, ids=[c["name"] for c in REFUSED])
def test_each_refusal_has_its_rules_customer_code(case: dict[str, Any]) -> None:
    assert case["customer"]["code"] == VECTOR["refusals"][case["box"]["refuse"]["rule"]]


def test_no_rules_still_lowers_max_tokens_to_the_gateways_cap() -> None:
    # An older platform sends no rules; the gateway lowers a plain request to 131,072 (#932),
    # so a sealed one is lowered to the same cap, never refused.
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 200_000}
    assert run(None, body) == {"rewrite": {"max_tokens": MAX_OUTPUT_TOKENS}}


@pytest.mark.parametrize(
    "rules",
    [
        {"v": 1, "images": {"allowed": "yes", "max_count": 1}},
        {"v": 1, "images": {"allowed": True, "max_count": -1}},
        {"v": 1, "max_output": 0},
        {"v": 1, "max_image_bytes": 0},
        {"v": 1, "max_image_bytes": "12582912"},
        {"v": 1, "efforts": ["low", "loud"]},
        {"v": 1, "efforts": ["low", "low"]},
        {"v": 1, "can_disable_thinking": 1},
        {"v": 2},
        [],
    ],
)
def test_bad_rules_are_a_platform_fault(rules: Any) -> None:
    with pytest.raises(gate.BadRulesError):
        gate.read_rules(rules)


def test_unknown_rule_keys_are_ignored() -> None:
    assert gate.read_rules({"v": 1, "later_rule": {"x": 1}}) == gate.read_rules({"v": 1})


def test_refusal_fields_carry_no_content() -> None:
    body = {"messages": [{"role": "user", "content": "secret words"}], "reasoning_effort": "max"}
    refused = run({"v": 1, "efforts": ["low"]}, body)["refuse"]
    assert "secret" not in json.dumps(refused)
    assert set(refused) <= {"rule", "param", "limit", "got", "value"}
