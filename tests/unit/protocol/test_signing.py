import pytest

from trishool_miner.protocol import signing
from trishool_miner.protocol.errors import ProtocolError

KEY = signing.new_private_key()
OTHER = signing.new_private_key()


def heartbeat(seq: int = 1) -> dict:
    return {"v": 1, "type": "heartbeat", "seq": seq, "body": {"in_flight": 0}}


def test_a_signed_message_verifies_with_its_key() -> None:
    signed = signing.sign(KEY, heartbeat())

    signing.verify(signing.public_key_text(KEY), signed)


def test_refuses_a_message_signed_by_another_key() -> None:
    signed = signing.sign(OTHER, heartbeat())

    with pytest.raises(ProtocolError) as refused:
        signing.verify(signing.public_key_text(KEY), signed)

    assert refused.value.code == "bad_signature"


def test_refuses_a_message_changed_after_signing() -> None:
    signed = signing.sign(KEY, heartbeat())
    signed["body"]["in_flight"] = 7

    with pytest.raises(ProtocolError) as refused:
        signing.verify(signing.public_key_text(KEY), signed)

    assert refused.value.code == "bad_signature"


@pytest.mark.parametrize("sig", ["", "not base64!", "AAAA"])
def test_refuses_a_garbled_signature(sig: str) -> None:
    signed = signing.sign(KEY, heartbeat()) | {"sig": sig}

    with pytest.raises(ProtocolError) as refused:
        signing.verify(signing.public_key_text(KEY), signed)

    assert refused.value.code == "bad_signature"


@pytest.mark.parametrize("public_key", ["", "short", "A" * 44])
def test_refuses_a_bad_public_key(public_key: str) -> None:
    with pytest.raises(ProtocolError) as refused:
        signing.verify(public_key, signing.sign(KEY, heartbeat()))

    assert refused.value.code in {"bad_key", "bad_signature"}


def test_private_key_round_trips_through_raw_bytes() -> None:
    restored = signing.private_key_from_bytes(signing.private_key_bytes(KEY))

    assert signing.public_key_text(restored) == signing.public_key_text(KEY)
