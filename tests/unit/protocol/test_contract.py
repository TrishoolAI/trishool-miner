"""The message contract, end to end on the box side. The shared vectors carry a `messages`
table written from the spec; the hub checks its own table and validator against the same file.

- The box's message table equals that table, and the table names exactly the spec's types.
- Every type has a valid frame without its optional fields and one with all of them, and
  invalid frames for a missing field, an unknown field and a wrong type.
- Every frame goes through the code the box runs: `LineClient.send` for what the box sends
  (a valid frame is sent byte for byte, an invalid body never leaves) and `LineClient._accept`
  for what the platform sends (valid accepted, invalid dropped with its code).
"""

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from pydantic import ValidationError

from tests.unit.box_state_overlay import bad_order_args, overlaid, raw_vectors
from trishool_miner.agent.config import AgentConfig
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.line.client import LineClient, _Connection
from trishool_miner.protocol import messages, objects, signing
from trishool_miner.protocol.errors import ProtocolError

ROOT = Path(__file__).parents[3]
VECTORS = overlaid(raw_vectors())
SPEC = (ROOT / "docs" / "box_protocol_v1.md").read_text()
CONTRACT = VECTORS["messages"]
PLATFORM_TYPES = frozenset(name for name, spec in CONTRACT.items() if spec["from"] != "box")

_SPEC_FROM = {"box": "box", "platform": "platform", "both ways": "both"}
_WRONG = {
    "int": "1",
    "str": 1,
    "bool": "true",
    "object": [],
    "str_list": "x",
}


def spec_message_types() -> dict[str, str]:
    """Type → sender from the spec's Messages table (the rows between its heading and the next)."""
    section = SPEC.split("\n## Messages\n", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| `([a-z_0-9]+)`†? \| ([a-z ]+) \|", section, flags=re.MULTILINE)
    found = {name: _SPEC_FROM[sender] for name, sender in rows}
    # Training (training_rev 1): key_rotated is an overlay until the training build lands.
    training = raw_vectors()["box_state"].get("training", {}).get("messages", {})
    return found | {name: row["from"] for name, row in training.items()}


def frames_of(kind: str, message_type: str) -> list[dict[str, Any]]:
    out = []
    for vector in VECTORS[kind]:
        try:
            message = json.loads(vector["frame"])
        except ValueError:
            continue
        if isinstance(message, dict) and message.get("type") == message_type:
            out.append(message)
    return out


def body_fault(message_type: str, body: Any) -> str:
    """Why `body` breaks the contract table: extra, wrong_type, missing, or ok."""
    spec = CONTRACT[message_type]
    if not isinstance(body, dict):
        return "wrong_type"
    if set(body) - set(spec["fields"]):
        return "extra"
    if any(_wrong_type(body[name], spec["fields"][name]) for name in body):
        return "wrong_type"
    if set(spec["fields"]) - set(spec["optional"]) - set(body):
        return "missing"
    return "ok"


def _wrong_type(value: Any, field_type: str) -> bool:
    if field_type == "int":
        return isinstance(value, bool) or not isinstance(value, int) or value < 0
    if field_type == "str_list":
        return not isinstance(value, list) or not all(isinstance(item, str) for item in value)
    return not isinstance(value, {"str": str, "bool": bool, "object": dict}[field_type])


# ---- the table ------------------------------------------------------------------------------


def test_the_contract_names_exactly_the_spec_message_types_and_senders() -> None:
    assert {name: spec["from"] for name, spec in CONTRACT.items()} == spec_message_types()


def test_the_box_message_table_is_the_contract() -> None:
    box = {
        name: {"from": spec.sender, "fields": dict(spec.fields), "optional": sorted(spec.optional)}
        for name, spec in messages.MESSAGES.items()
    }

    assert box == CONTRACT


# ---- completeness ---------------------------------------------------------------------------


@pytest.mark.parametrize("message_type", sorted(CONTRACT))
def test_every_type_has_valid_frames_with_and_without_each_optional_field(
    message_type: str,
) -> None:
    spec = CONTRACT[message_type]
    bodies = [message["body"] for message in frames_of("valid", message_type)]

    assert bodies, f"no valid vector for {message_type}"
    assert set().union(*bodies) == set(spec["fields"]), "some field is in no valid vector"
    for name in spec["optional"]:
        assert any(name not in body for body in bodies), f"no valid vector without {name}"
    if spec["from"] == "both":
        senders = {
            v["sender"] for v in VECTORS["valid"] if json.loads(v["frame"])["type"] == message_type
        }
        assert senders == {"box", "platform"}


@pytest.mark.parametrize("message_type", sorted(CONTRACT))
def test_every_type_has_invalid_frames_for_missing_extra_and_wrong_type(message_type: str) -> None:
    spec = CONTRACT[message_type]
    invalid = frames_of("invalid", message_type)
    faults = {body_fault(message_type, message["body"]) for message in invalid}

    wanted = {"extra", "wrong_type"}
    if set(spec["fields"]) - set(spec["optional"]):
        wanted.add("missing")
    assert wanted <= faults


@pytest.mark.parametrize("message_type", sorted(CONTRACT))
def test_each_field_of_each_type_has_a_wrong_type_frame(message_type: str) -> None:
    spec = CONTRACT[message_type]
    covered = set()
    for message in frames_of("invalid", message_type):
        body = message["body"]
        if isinstance(body, dict) and not set(body) - set(spec["fields"]):
            covered |= {n for n in body if _wrong_type(body[n], spec["fields"][n])}

    assert covered == set(spec["fields"])


def test_the_completeness_checks_see_a_contract_break() -> None:
    """The classifier the checks above rely on spots each kind of fault."""
    assert body_fault("done", {"request_id": "r", "receipt": {}, "aci_receipt": {}}) == "ok"
    assert body_fault("done", {"request_id": "r", "receipt": {}, "note": 1}) == "extra"
    assert body_fault("done", {"request_id": "r", "receipt": []}) == "wrong_type"
    assert body_fault("done", {"request_id": "r"}) == "missing"
    for field_type, wrong in _WRONG.items():
        assert _wrong_type(wrong, field_type)


# ---- the code the box runs ------------------------------------------------------------------


class _Socket:
    def __init__(self) -> None:
        self.sent: list[str | bytes] = []

    async def send(self, frame: str | bytes) -> None:
        self.sent.append(frame)


def _vector_key(name: str) -> Ed25519PrivateKey:
    seed = VECTORS["test_key_seed_text"].format(name=name).encode()
    return signing.private_key_from_bytes(hashlib.sha256(seed).digest())


def _client() -> LineClient:
    keys = BoxKeys(
        _vector_key("box_session"),
        X25519PrivateKey.generate(),
        Ed25519PrivateKey.generate(),
        MLKEM768PrivateKey.generate(),
        0,
    )
    config = AgentConfig(
        line_url="wss://platform.invalid/v1/box/connect",
        control_pubkey=VECTORS["public_keys"]["control"],
    )
    return LineClient(config, keys, None, None, None)  # type: ignore[arg-type]


def _connection(client: LineClient, out_seq: int = 0) -> _Connection:
    conn = _Connection(_Socket())  # type: ignore[arg-type]
    conn.out_seq = out_seq
    conn.line_key = VECTORS["public_keys"]["line"]
    client._conn = conn
    return conn


BOX_VALID = [v for v in VECTORS["valid"] if v["sender"] == "box"]
PLATFORM_VALID = [v for v in VECTORS["valid"] if v["sender"] == "platform"]
BOX_STATE_BAD_ARGS = bad_order_args()
PLATFORM_INVALID = [
    v for v in VECTORS["invalid"] if v["sender"] == "platform" and v not in BOX_STATE_BAD_ARGS
]


def _sendable(vector: dict[str, Any]) -> bool:
    """A box frame whose fault is in its type or body: what `send` is given to build."""
    try:
        message = json.loads(vector["frame"])
    except ValueError:
        return False
    return (
        isinstance(message, dict)
        and set(message) == messages.ENVELOPE_KEYS
        and message["v"] == messages.VERSION
        and isinstance(message["seq"], int)
        and message["seq"] >= 1
        and vector["code"] != "bad_signature"
    )


BOX_INVALID = [v for v in VECTORS["invalid"] if v["sender"] == "box" and _sendable(v)]


@pytest.mark.parametrize("vector", BOX_VALID, ids=lambda vector: vector["name"])
async def test_line_client_sends_every_valid_box_frame_byte_for_byte(vector: dict) -> None:
    message = json.loads(vector["frame"])
    client = _client()
    conn = _connection(client, out_seq=message["seq"] - 1)

    await client.send(message["type"], message["body"])

    assert conn.ws.sent == [vector["frame"]]  # type: ignore[attr-defined]


@pytest.mark.parametrize("vector", BOX_INVALID, ids=lambda vector: vector["name"])
async def test_line_client_never_sends_an_invalid_box_frame(vector: dict) -> None:
    message = json.loads(vector["frame"])
    client = _client()
    conn = _connection(client, out_seq=message["seq"] - 1)

    with pytest.raises(ProtocolError) as refused:
        await client.send(message["type"], message["body"])

    assert refused.value.code == vector["code"]
    assert conn.ws.sent == []  # type: ignore[attr-defined]


def _dropped(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.trishool_fields.get("reason")  # type: ignore[attr-defined]
        for record in caplog.records
        if getattr(record, "trishool_event", None) == "frame_dropped"
    ]


@pytest.mark.parametrize("vector", PLATFORM_VALID, ids=lambda vector: vector["name"])
def test_line_client_accepts_every_valid_platform_frame(
    vector: dict, caplog: pytest.LogCaptureFixture
) -> None:
    client = _client()

    env = client._accept(_connection(client), vector["frame"], PLATFORM_TYPES)

    assert env is not None, _dropped(caplog)
    assert env.raw == json.loads(vector["frame"])


@pytest.mark.parametrize("vector", PLATFORM_INVALID, ids=lambda vector: vector["name"])
def test_line_client_drops_every_invalid_platform_frame_with_its_code(
    vector: dict, caplog: pytest.LogCaptureFixture
) -> None:
    client = _client()
    caplog.set_level(logging.WARNING)

    env = client._accept(_connection(client), vector["frame"], PLATFORM_TYPES)

    assert env is None
    assert _dropped(caplog) == [vector["code"]]


@pytest.mark.parametrize("vector", BOX_STATE_BAD_ARGS, ids=lambda vector: vector["name"])
def test_a_box_state_order_with_bad_args_is_refused_by_its_shape(vector: dict) -> None:
    body = json.loads(vector["frame"])["body"]

    with pytest.raises(ValidationError):
        objects.ARGS[body["action"]].model_validate(body["args"])
