"""Field refusals on the wire (request_gate_v1.json "field_refusals"): every refusal the vector
names is a valid `failed` line, and a malformed field list is a protocol fault. The answers plain
and sealed get are checked end to end in wire/test_wire_field_refusals.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.protocol import messages

VECTOR = json.loads((Path(__file__).parents[3] / "vectors" / "request_gate_v1.json").read_text())
REFUSED = [c for c in VECTOR["field_refusals"] if "pass" not in c["box"]]


def refusal(box: dict[str, Any]) -> dict[str, Any]:
    if box["rule"] in ("content_part", "image_not_data"):
        box = box | {"param": "messages"}
    return {"request_id": "r1", "code": "request_refused", **box}


@pytest.mark.parametrize("case", REFUSED, ids=[c["name"] for c in REFUSED])
def test_every_refusal_is_a_valid_failed_line(case: dict[str, Any]) -> None:
    messages.check_body("failed", refusal(case["box"]))


@pytest.mark.parametrize(
    "detail",
    [
        {"rule": "invalid_param"},
        {"rule": "invalid_param", "problems": []},
        {"rule": "invalid_param", "problems": ["temperature"]},
        {"rule": "invalid_param", "problems": [{"param": "a b"}]},
        {"rule": "invalid_param", "problems": [{"param": "temperature", "extra": 1}]},
        {"rule": "invalid_param", "problems": [{"param": "n", "got": 1.5}]},
        {"rule": "invalid_param", "problems": [{"param": "n", "got": True}]},
        {"rule": "invalid_param", "problems": [{"param": "n", "required": False}]},
        {"rule": "invalid_param", "problems": [{"param": f"tools[{i}]"} for i in range(65)]},
        {"rule": "invalid_param", "param": "messages", "problems": [{"param": "n"}]},
        {"rule": "content_part", "param": "messages", "problems": [{"param": "n"}]},
        {"rule": "content_part"},
        {"rule": "too_many_images", "param": "messages", "problems": [{"param": "n"}]},
    ],
    ids=lambda detail: json.dumps(detail)[:60],
)
def test_a_bad_field_list_is_a_protocol_fault(detail: dict[str, Any]) -> None:
    with pytest.raises(messages.ProtocolError):
        messages.check_body("failed", {"request_id": "r1", "code": "request_refused", **detail})


def test_a_field_list_rides_only_beside_request_refused() -> None:
    with pytest.raises(messages.ProtocolError):
        messages.check_body(
            "failed", {"request_id": "r1", "code": "invalid_input", "problems": [{"param": "n"}]}
        )
