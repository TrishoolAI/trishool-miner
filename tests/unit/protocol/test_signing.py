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


@pytest.mark.parametrize("text", ["a=", "!!!!", "a+b/", "AAA A", "A", "AAAA="])
def test_refuses_padded_or_foreign_alphabet_text(text: str) -> None:
    with pytest.raises(ProtocolError) as refused:
        signing.from_text(text)

    assert refused.value.code == "bad_encoding"


def test_text_round_trip_has_no_padding() -> None:
    for length in range(10):
        raw = bytes(range(250, 250 - length, -1))

        text = signing.to_text(raw)

        assert "=" not in text
        assert signing.from_text(text) == raw


def test_key_id_is_a_prefixed_fingerprint_of_the_public_key() -> None:
    raw = signing.public_key_bytes(KEY)

    assert signing.key_id(raw) == signing.key_id(signing.public_key_bytes(KEY.public_key()))
    assert signing.key_id(raw).startswith("ed25519:")
    assert len(signing.key_id(raw)) == len("ed25519:") + 32
