"""The fixed message list. Anything not listed here, or with a missing, extra or wrongly
typed field, is refused before any signature check or lookup.

Floats are refused everywhere: they have no single canonical text, so the same message
could sign differently in two languages. Customer request bodies travel as a JSON string.
"""

import json
from dataclasses import dataclass
from typing import Any, Literal

from trishool_miner.protocol.errors import ProtocolError

VERSION = 1
# Evidence bundles (8 GPU proofs) are the largest frames; 1 MiB leaves room.
MAX_FRAME_BYTES = 1024 * 1024

Sender = Literal["box", "platform"]
FieldType = Literal["int", "str", "bool", "object"]


@dataclass(frozen=True)
class MessageSpec:
    sender: Sender
    fields: dict[str, FieldType]


MESSAGES: dict[str, MessageSpec] = {
    # Box → platform. `hello` is signed by the session key it carries.
    "hello": MessageSpec(
        "box",
        {"miner_key": "str", "release": "str", "session_key": "str", "declared": "object"},
    ),
    "evidence": MessageSpec("box", {"nonce": "str", "evidence": "object"}),
    "heartbeat": MessageSpec("box", {"in_flight": "int"}),
    "chunk": MessageSpec("box", {"request_id": "str", "index": "int", "data": "str"}),
    "done": MessageSpec("box", {"request_id": "str", "receipt": "object"}),
    "failed": MessageSpec("box", {"request_id": "str", "code": "str"}),
    "order_result": MessageSpec("box", {"order_id": "str", "ok": "bool", "code": "str"}),
    # Platform → box. challenge, admitted, refused and order are signed by the control key;
    # request and cancel by the line key that `admitted` introduces.
    "challenge": MessageSpec("platform", {"nonce": "str", "expires_at": "int"}),
    "admitted": MessageSpec(
        "platform", {"server_id": "str", "line_key": "str", "heartbeat_s": "int"}
    ),
    "refused": MessageSpec("platform", {"code": "str"}),
    "request": MessageSpec("platform", {"request_id": "str", "payload": "str"}),
    "cancel": MessageSpec("platform", {"request_id": "str"}),
    "order": MessageSpec(
        "platform",
        {"order_id": "str", "action": "str", "args": "object", "to": "str", "expires_at": "int"},
    ),
}

ENVELOPE_KEYS = frozenset({"v", "type", "seq", "body", "sig"})


@dataclass(frozen=True)
class Envelope:
    type: str
    seq: int
    body: dict[str, Any]
    raw: dict[str, Any]


def canonical(message: dict[str, Any]) -> bytes:
    """The bytes that are signed: the message without `sig`, keys sorted, no spaces."""
    unsigned = {key: value for key, value in message.items() if key != "sig"}
    return json.dumps(
        unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def encode(message: dict[str, Any]) -> bytes:
    return json.dumps(message, separators=(",", ":"), ensure_ascii=False).encode()


def parse(raw: bytes | str, *, sender: Sender) -> Envelope:
    """Checks shape only (cheap). The caller verifies the signature next."""
    if len(raw) > MAX_FRAME_BYTES:
        raise ProtocolError("frame_too_large")
    try:
        message = json.loads(raw, parse_float=_refuse_float, parse_constant=_refuse_float)
    except ProtocolError:
        raise
    except (ValueError, RecursionError):
        raise ProtocolError("bad_frame") from None
    if not isinstance(message, dict):
        raise ProtocolError("bad_frame")
    if set(message) != ENVELOPE_KEYS:
        raise ProtocolError("bad_field", "envelope keys")
    if message["v"] != VERSION:
        raise ProtocolError("bad_version")
    spec = MESSAGES.get(message["type"]) if isinstance(message["type"], str) else None
    if spec is None:
        raise ProtocolError("unknown_type")
    if spec.sender != sender:
        raise ProtocolError("wrong_direction")
    if not _is_int(message["seq"]) or message["seq"] < 1:
        raise ProtocolError("bad_field", "seq")
    if not isinstance(message["sig"], str):
        raise ProtocolError("bad_field", "sig")
    check_body(message["type"], message["body"])
    return Envelope(type=message["type"], seq=message["seq"], body=message["body"], raw=message)


def check_body(message_type: str, body: Any) -> None:
    fields = MESSAGES[message_type].fields
    if not isinstance(body, dict) or set(body) != set(fields):
        raise ProtocolError("bad_field", "body keys")
    for name, field_type in fields.items():
        if not _has_type(body[name], field_type):
            raise ProtocolError("bad_field", name)


def _has_type(value: Any, field_type: FieldType) -> bool:
    match field_type:
        case "int":
            return _is_int(value) and value >= 0
        case "str":
            return isinstance(value, str)
        case "bool":
            return isinstance(value, bool)
        case "object":
            return isinstance(value, dict)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _refuse_float(_text: str) -> None:
    raise ProtocolError("bad_field", "floats are not allowed")
