"""The box side of the protocol against the shared test vectors. The platform checks its
side against the same file, so the two stay compatible without sharing code."""

import hashlib
import json
from pathlib import Path

import pytest

from trishool_miner.protocol import messages, signing
from trishool_miner.protocol.errors import ProtocolError

VECTORS = json.loads((Path(__file__).parents[2] / "vectors" / "box_protocol_v1.json").read_text())
VALID = {vector["name"]: vector for vector in VECTORS["valid"]}


def vector_key(name: str) -> signing.Ed25519PrivateKey:
    seed = VECTORS["test_key_seed_text"].format(name=name).encode()
    return signing.private_key_from_bytes(hashlib.sha256(seed).digest())


def test_test_keys_match_their_published_public_keys() -> None:
    for name, public_key in VECTORS["public_keys"].items():
        assert signing.public_key_text(vector_key(name)) == public_key


@pytest.mark.parametrize("vector", VECTORS["valid"], ids=lambda vector: vector["name"])
def test_every_valid_frame_parses_and_verifies(vector: dict) -> None:
    parsed = messages.parse(vector["frame"], sender=vector["sender"])

    signing.verify(VECTORS["public_keys"][vector["signed_by"]], parsed.raw)
    assert messages.canonical(parsed.raw).decode() == vector["canonical"]


@pytest.mark.parametrize(
    "vector",
    [vector for vector in VECTORS["valid"] if vector["sender"] == "box"],
    ids=lambda vector: vector["name"],
)
def test_the_box_signs_its_messages_byte_for_byte_as_the_vectors(vector: dict) -> None:
    message = json.loads(vector["frame"])
    unsigned = {key: value for key, value in message.items() if key != "sig"}

    signed = signing.sign(vector_key(vector["signed_by"]), unsigned)

    assert signed["sig"] == message["sig"]


@pytest.mark.parametrize("vector", VECTORS["invalid"], ids=lambda vector: vector["name"])
def test_every_invalid_frame_is_refused_with_its_code(vector: dict) -> None:
    with pytest.raises(ProtocolError) as refused:
        parsed = messages.parse(vector["frame"], sender=vector["sender"])
        signing.verify(VECTORS["public_keys"][vector["signed_by"]], parsed.raw)

    assert refused.value.code == vector["code"]
