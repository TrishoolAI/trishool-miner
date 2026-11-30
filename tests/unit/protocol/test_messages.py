import pytest

from trishool_miner.protocol import messages
from trishool_miner.protocol.errors import ProtocolError


def envelope(**overrides: object) -> dict:
    base = {
        "v": 1,
        "type": "heartbeat",
        "seq": 3,
        "body": {"in_flight": 0},
        "sig": "AA",
    }
    return base | overrides


def test_parses_a_known_message() -> None:
    parsed = messages.parse(messages.encode(envelope()), sender="box")

    assert parsed.type == "heartbeat"
    assert parsed.seq == 3


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        (b"not json", "bad_frame"),
        (b"[1, 2]", "bad_frame"),
        (messages.encode(envelope(v=2)), "bad_version"),
        (messages.encode(envelope(type="shell")), "unknown_type"),
        (messages.encode(envelope(type="challenge")), "wrong_direction"),
        (messages.encode(envelope(seq=0)), "bad_field"),
        (messages.encode(envelope(seq="3")), "bad_field"),
        (messages.encode(envelope(body={})), "bad_field"),
        (messages.encode(envelope(body={"in_flight": 0, "extra": 1})), "bad_field"),
        (messages.encode(envelope(body={"in_flight": True})), "bad_field"),
        (messages.encode(envelope(body={"in_flight": 0.5})), "bad_field"),
        (messages.encode(envelope(sig=None)), "bad_field"),
        (messages.encode(envelope(extra=1)), "bad_field"),
    ],
)
def test_refuses_malformed_messages(raw: bytes, code: str) -> None:
    with pytest.raises(ProtocolError) as refused:
        messages.parse(raw, sender="box")

    assert refused.value.code == code


def test_refuses_a_frame_over_the_size_limit() -> None:
    raw = b" " * (messages.MAX_FRAME_BYTES + 1)

    with pytest.raises(ProtocolError) as refused:
        messages.parse(raw, sender="box")

    assert refused.value.code == "frame_too_large"


def test_canonical_bytes_ignore_key_order_and_the_signature() -> None:
    first = {"b": 1, "a": {"y": 2, "x": 1}, "sig": "one"}
    second = {"a": {"x": 1, "y": 2}, "b": 1, "sig": "two"}

    assert messages.canonical(first) == messages.canonical(second) == b'{"a":{"x":1,"y":2},"b":1}'


def test_every_message_has_a_direction() -> None:
    assert {spec.sender for spec in messages.MESSAGES.values()} == {"box", "platform"}
