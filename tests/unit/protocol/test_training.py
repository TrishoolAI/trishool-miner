"""Training protocol (design §4a/§4b, training_rev 1): the `training` order's args, the
`key_rotated` message and its rotation statement. The statement and both signatures match the
shared vectors byte for byte; anything else is refused."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest
from pydantic import ValidationError

from tests.unit.box_state_overlay import raw_vectors
from trishool_miner.protocol import messages, signing, training
from trishool_miner.protocol.errors import ProtocolError
from trishool_miner.protocol.objects import ARGS, Declared, TrainingArgs
from trishool_miner.protocol.orders import ACTIONS

VECTORS = raw_vectors()
TRAINING = VECTORS["box_state"]["training"]


def key(seed_text: str) -> signing.Ed25519PrivateKey:
    return signing.private_key_from_bytes(hashlib.sha256(seed_text.encode()).digest())


OLD = key(TRAINING["box_key_seed_texts"]["old"])
NEW = key(TRAINING["box_key_seed_texts"]["new"])
SESSION = key(VECTORS["test_key_seed_text"].format(name="box_session"))


def test_the_vector_keys_are_the_published_ones() -> None:
    assert signing.public_key_text(OLD) == TRAINING["public_keys"]["box_key_old"]
    assert signing.public_key_text(NEW) == TRAINING["public_keys"]["box_key_new"]


def test_the_rotation_statement_is_the_vector_byte_for_byte() -> None:
    statement = training.rotation_statement(
        old_box_key=signing.public_key_text(OLD),
        new_box_key=signing.public_key_text(NEW),
        session_key=signing.public_key_text(SESSION),
        target_gen=11,
    )

    assert statement == TRAINING["statement"]
    assert training.canonical(statement).decode() == TRAINING["statement_canonical"]


def test_the_key_rotated_body_and_frame_are_the_vectors() -> None:
    vector = TRAINING["valid"][0]
    frame = json.loads(vector["frame"])

    body = training.key_rotated_body(
        OLD, signing.public_key_text(NEW), signing.public_key_text(SESSION), 11
    )
    signed = signing.sign(SESSION, {k: v for k, v in frame.items() if k != "sig"})

    assert body == frame["body"]
    assert signed["sig"] == frame["sig"]
    messages.check_body("key_rotated", body)


def test_the_old_key_signature_verifies_and_a_new_key_signature_does_not() -> None:
    good = TRAINING["valid"][0]
    forged = TRAINING["invalid"][0]
    session = signing.public_key_text(SESSION)
    old = signing.public_key_text(OLD)

    training.verify_key_rotated(old, session, json.loads(good["frame"])["body"])
    with pytest.raises(ProtocolError, match="old_box_key_sig_invalid"):
        training.verify_key_rotated(old, session, json.loads(forged["frame"])["body"])


@pytest.mark.parametrize(
    "body",
    [
        {"new_box_key": "x", "old_box_key_sig": "y"},
        {"new_box_key": "x", "target_gen": "1", "old_box_key_sig": "y"},
        {"new_box_key": "x", "target_gen": 1, "old_box_key_sig": "y", "extra": 1},
    ],
)
def test_a_misshapen_key_rotated_is_refused(body: dict[str, Any]) -> None:
    with pytest.raises(ProtocolError, match="bad_field"):
        messages.check_body("key_rotated", body)


def test_training_is_an_order_action_with_strict_args() -> None:
    assert "training" in ACTIONS
    assert ARGS["training"] is TrainingArgs
    assert TrainingArgs(target_gen=3, step="claim").step == "claim"


@pytest.mark.parametrize(
    "args",
    [
        {"target_gen": 0, "step": "claim"},
        {"target_gen": 1, "step": "wipe"},
        {"target_gen": "1", "step": "claim"},
        {"step": "claim"},
        {"target_gen": 1, "step": "open", "until": 5},
    ],
)
def test_bad_training_args_are_refused(args: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        TrainingArgs.model_validate(args)


def test_hello_may_declare_training() -> None:
    assert "training" in Declared.model_fields
    assert Declared.model_fields["training"].default is None


def test_the_training_steps_are_listed_in_order() -> None:
    assert training.STEPS == (
        "claimed",
        "emptying",
        "empty",
        "access_open",
        "in_use",
        "access_closed",
        "wiping",
    )
