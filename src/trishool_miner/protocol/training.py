"""Training protocol (design §4a/§4b, training_rev 1): the box-key rotation statement that
`key_rotated` carries, and its check.

At the end of a training job the agent (never the user's shell) makes a new box key and sends
`key_rotated` over the line it held since before the claim: the envelope is signed by the session
key and `old_box_key_sig` by the OLD box key over the statement below, so the platform knows the
same box and the same agent session asked for this exact new key. Anything else is refused.
"""

from __future__ import annotations

from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.protocol import signing
from trishool_miner.protocol.errors import ProtocolError
from trishool_miner.protocol.messages import canonical, check_body

PURPOSE = "trishool.box_key.rotated.v1"
STEPS = ("claimed", "emptying", "empty", "access_open", "in_use", "access_closed", "wiping")
PRINCIPAL = "trishool-train"


def rotation_statement(
    *, old_box_key: str, new_box_key: str, session_key: str, target_gen: int
) -> dict[str, Any]:
    return {
        "purpose": PURPOSE,
        "old_box_key": old_box_key,
        "new_box_key": new_box_key,
        "session_key": session_key,
        "target_gen": target_gen,
    }


def key_rotated_body(
    old_box_key: Ed25519PrivateKey, new_box_key: str, session_key: str, target_gen: int
) -> dict[str, Any]:
    statement = rotation_statement(
        old_box_key=signing.public_key_text(old_box_key),
        new_box_key=new_box_key,
        session_key=session_key,
        target_gen=target_gen,
    )
    return {
        "new_box_key": new_box_key,
        "target_gen": target_gen,
        "old_box_key_sig": signing.sign_bytes(old_box_key, canonical(statement)),
    }


def verify_key_rotated(old_box_key: str, session_key: str, body: dict[str, Any]) -> None:
    """Raise unless `body` is well formed and signed by `old_box_key` for this session."""
    check_body("key_rotated", body)
    statement = rotation_statement(
        old_box_key=old_box_key,
        new_box_key=body["new_box_key"],
        session_key=session_key,
        target_gen=body["target_gen"],
    )
    try:
        signing.verify_bytes(old_box_key, canonical(statement), body["old_box_key_sig"])
    except ProtocolError as exc:
        raise ProtocolError("old_box_key_sig_invalid") from exc
