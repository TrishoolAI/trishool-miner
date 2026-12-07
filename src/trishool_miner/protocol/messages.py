"""The fixed message list. Anything not listed here, or with a missing, extra or wrongly
typed field, is refused before any signature check or lookup.

Floats are refused everywhere: they have no single canonical text, so the same message
could sign differently in two languages. Customer request bodies travel as a JSON string.
"""

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from trishool_miner.protocol.errors import ProtocolError

VERSION = 1
# A customer request is one message, so the box accepts a frame up to 64 MiB.
# The hub still rejects anything the box sends that is over 1 MiB.
MAX_FRAME_BYTES = 64 * 1024 * 1024

Sender = Literal["box", "platform"]
SpecSender = Literal["box", "platform", "both"]
KeyRole = Literal["session", "control", "line"]
FieldType = Literal["int", "str", "bool", "object", "str_list"]
FINGERPRINT = r"^[0-9a-f]{32}$"
MAX_FINGERPRINTS = 2000
ENGINE_NAMES = frozenset({"vllm", "sglang"})


@dataclass(frozen=True)
class MessageSpec:
    sender: SpecSender
    fields: dict[str, FieldType]
    optional: frozenset[str] = frozenset()


MESSAGES: dict[str, MessageSpec] = {
    # Box → platform. `hello` is signed by the session key it carries.
    "hello": MessageSpec(
        "box",
        {"miner_key": "str", "release": "str", "session_key": "str", "declared": "object"},
    ),
    "evidence": MessageSpec("box", {"nonce": "str", "evidence": "object"}),
    # The answer to order gpu_refresh: AttestGpu's exact body for the hub's nonce.
    "gpu_evidence": MessageSpec("box", {"nonce": "str", "evidence": "str"}),
    "heartbeat": MessageSpec(
        "box",
        {
            "in_flight": "int",
            "kv_cache_pct": "int",
            "queued": "int",
            "gpu_errors": "int",
            "gpu_slowdown_ms": "int",
        },
        optional=frozenset({"kv_cache_pct", "queued", "gpu_errors", "gpu_slowdown_ms"}),
    ),
    "chunk": MessageSpec("box", {"request_id": "str", "index": "int", "data": "str"}),
    # aci_receipt: the same request in Phala ACI's format, sent when the receipt context said
    # aci: true (the platform's hub lists it as optional too).
    "done": MessageSpec(
        "box",
        {"request_id": "str", "receipt": "object", "aci_receipt": "object"},
        optional=frozenset({"aci_receipt"}),
    ),
    "failed": MessageSpec("box", {"request_id": "str", "code": "str"}),
    "order_result": MessageSpec("box", {"order_id": "str", "ok": "bool", "code": "str"}),
    # Platform → box. challenge, admitted, refused and order are signed by the control key.
    # On a plaintext line, request, e2e_request and cancel are signed by the line key
    # `admitted` introduces. On an encrypted line that signature is not required
    # (see protocol/linecrypt.py): the sig is "" and is not checked.
    "challenge": MessageSpec("platform", {"nonce": "str", "expires_at": "int"}),
    "admitted": MessageSpec(
        "platform",
        {
            "server_id": "str",
            "heartbeat_s": "int",
            "nonce": "str",
            "line_kex": "str",
            "enc": "str",
            "compress_answers": "bool",
            "line_key": "str",
        },
        optional=frozenset({"nonce", "line_kex", "enc", "compress_answers", "line_key"}),
    ),
    "refused": MessageSpec("platform", {"code": "str"}),
    # `receipt` (receipt v2): sent only to a box that declared receipt_versions with 2.
    "request": MessageSpec(
        "platform",
        {"request_id": "str", "payload": "str", "receipt": "object"},
        optional=frozenset({"receipt"}),
    ),
    "e2e_request": MessageSpec(
        "platform",
        {
            "request_id": "str",
            "blob": "str",
            "headers": "object",
            "trishool": "object",
            "receipt": "object",
        },
        optional=frozenset({"receipt"}),
    ),
    "cancel": MessageSpec("platform", {"request_id": "str"}),
    "order": MessageSpec(
        "platform",
        {"order_id": "str", "action": "str", "args": "object", "to": "str", "expires_at": "int"},
    ),
    # Additions to the tested draft (see "Changes from the tested draft" in the spec).
    "status": MessageSpec(
        "box", {"state": "str", "step": "str", "error_code": "str", "detail": "object"}
    ),
    "weights_key": MessageSpec(
        "platform", {"model_release_id": "str", "epk": "str", "nonce": "str", "ct": "str"}
    ),
    "ssh_open": MessageSpec("platform", {"session_id": "str"}),
    "ssh_data": MessageSpec("both", {"session_id": "str", "data": "str"}),
    "ssh_close": MessageSpec("both", {"session_id": "str", "reason": "str"}),
    "ssh_recording": MessageSpec(
        "box", {"session_id": "str", "part": "int", "final": "bool", "data": "str"}
    ),
    "cache_report": MessageSpec("box", {"held": "str_list", "dropped": "str_list"}),
    # Customer attestation. `keys` follows an end-to-end rotation. `attest` is a hub message
    # signed like `request` (on an encrypted line the sig is empty and is not checked).
    "keys": MessageSpec("box", {"e2e_key": "str", "not_after": "int"}),
    "attest": MessageSpec("platform", {"nonce": "str"}),
    "attest_result": MessageSpec(
        "box",
        {
            "attestation": "str",
            "info": "str",
            "gpu": "str",
            "keyset_digest": "str",
            "card": "str",
            "error": "str",
            "gpu_attestation": "str",
            "gpu_evidence_sha256": "str",
            "gpu_refresh_nonce": "str",
        },
        optional=frozenset(
            {
                "attestation",
                "info",
                "gpu",
                "keyset_digest",
                "card",
                "error",
                "gpu_attestation",
                "gpu_evidence_sha256",
                "gpu_refresh_nonce",
            }
        ),
    ),
}

_KEYSET_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}\Z")
_ATTEST_OK = frozenset({"attestation", "info", "gpu", "keyset_digest"})
# The second quote that binds the current GPU evidence; all three or none.
_ATTEST_GPU_BOUND = frozenset({"gpu_attestation", "gpu_evidence_sha256", "gpu_refresh_nonce"})

# Platform messages signed by the control key; every other platform message by the line key.
CONTROL_SIGNED = frozenset({"challenge", "admitted", "refused", "order", "weights_key"})

ENVELOPE_KEYS = frozenset({"v", "type", "seq", "body", "sig"})


@dataclass(frozen=True)
class Envelope:
    type: str
    seq: int
    body: dict[str, Any]
    raw: dict[str, Any]


def signing_role(message_type: str, sender: Sender) -> KeyRole:
    """Which key signs this message when `sender` sends it."""
    if sender == "box":
        return "session"
    return "control" if message_type in CONTROL_SIGNED else "line"


def canonical(message: dict[str, Any]) -> bytes:
    """The bytes that are signed: the message without `sig`, keys sorted, no spaces."""
    return canonical_json({key: value for key, value in message.items() if key != "sig"})


def canonical_json(value: Any) -> bytes:
    """Any JSON value as canonical bytes: keys sorted, no spaces, UTF-8, no NaN."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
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
    if spec.sender not in (sender, "both"):
        raise ProtocolError("wrong_direction")
    if not _is_int(message["seq"]) or message["seq"] < 1:
        raise ProtocolError("bad_field", "seq")
    if not isinstance(message["sig"], str):
        raise ProtocolError("bad_field", "sig")
    check_body(message["type"], message["body"])
    return Envelope(type=message["type"], seq=message["seq"], body=message["body"], raw=message)


def check_body(message_type: str, body: Any) -> None:
    spec = MESSAGES[message_type]
    required = set(spec.fields) - set(spec.optional)
    if not isinstance(body, dict) or not required <= set(body) <= set(spec.fields):
        raise ProtocolError("bad_field", "body keys")
    for name in body:
        if not _has_type(body[name], spec.fields[name]):
            raise ProtocolError("bad_field", name)
    if message_type == "heartbeat" and "kv_cache_pct" in body and body["kv_cache_pct"] > 100:
        raise ProtocolError("bad_field", "kv_cache_pct")
    if message_type == "cache_report":
        _check_fingerprints(body)
    if message_type == "status":
        engine = body["detail"].get("engine")
        if "engine" in body["detail"]:
            _check_engine(engine)
    if message_type == "admitted":
        _check_admitted(body)
    if message_type == "attest_result":
        _check_attest_result(body)


def without_floats(value: Any) -> Any:
    """A copy of a JSON value that is safe to send: whole floats become integers, any other
    float becomes its text. Only used on outside data (attestation blobs) the box relays."""
    if isinstance(value, float):
        return int(value) if value.is_integer() else repr(value)
    if isinstance(value, dict):
        return {key: without_floats(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [without_floats(item) for item in value]
    return value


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
        case "str_list":
            return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _refuse_float(_text: str) -> None:
    raise ProtocolError("bad_field", "floats are not allowed")


def _check_fingerprints(body: dict[str, Any]) -> None:
    pattern = re.compile(FINGERPRINT)
    for name in ("held", "dropped"):
        items = body[name]
        if len(items) > MAX_FINGERPRINTS or any(pattern.fullmatch(item) is None for item in items):
            raise ProtocolError("bad_field", name)


def _check_admitted(body: dict[str, Any]) -> None:
    enc = body.get("enc", "aes-256-gcm")
    if enc not in ("aes-256-gcm", "none"):
        raise ProtocolError("bad_field", "enc")
    if "line_kex" not in body:
        return
    from trishool_miner.protocol.signing import from_text

    try:
        raw = from_text(body["line_kex"])
    except ProtocolError:
        raise ProtocolError("bad_field", "line_kex") from None
    if len(raw) != 32:
        raise ProtocolError("bad_field", "line_kex")


def _check_attest_result(body: dict[str, Any]) -> None:
    keys = set(body)
    if keys == {"error"}:
        if body["error"] == "":
            raise ProtocolError("bad_field", "error")
        return
    # `card` is optional so boxes from before it still parse; a box built now always sends it.
    bound = keys & _ATTEST_GPU_BOUND
    if bound and bound != _ATTEST_GPU_BOUND:
        raise ProtocolError("bad_field", "gpu_attestation")
    plain = keys - {"card"} - _ATTEST_GPU_BOUND
    if plain == _ATTEST_OK and _KEYSET_DIGEST.fullmatch(body["keyset_digest"]):
        return
    raise ProtocolError("bad_field", "body keys")


def _check_engine(engine: Any) -> None:
    names = ("name", "version", "block_tokens", "capacity_tokens", "cache_events")
    if not isinstance(engine, dict) or set(engine) != set(names):
        raise ProtocolError("bad_field", "engine")
    if engine["name"] not in ENGINE_NAMES or not isinstance(engine["version"], str):
        raise ProtocolError("bad_field", "engine")
    if engine["version"] == "" or not _is_int(engine["block_tokens"]) or engine["block_tokens"] < 1:
        raise ProtocolError("bad_field", "engine")
    if not _is_int(engine["capacity_tokens"]) or engine["capacity_tokens"] < 1:
        raise ProtocolError("bad_field", "engine")
    if not isinstance(engine["cache_events"], bool):
        raise ProtocolError("bad_field", "engine")
