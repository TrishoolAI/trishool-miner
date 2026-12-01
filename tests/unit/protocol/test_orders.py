import uuid

import pytest

from trishool_miner.protocol import orders, signing
from trishool_miner.protocol.errors import ProtocolError

CONTROL = signing.new_private_key()
CONTROL_PUBLIC = signing.public_key_text(CONTROL)
BOX_SESSION = signing.public_key_text(signing.new_private_key())
NOW_MS = 1_800_000_000_000


def order(action: str = "drain") -> dict:
    """What the platform sends: an order signed by its control key."""
    body = {
        "order_id": uuid.uuid4().hex,
        "action": action,
        "args": {},
        "to": BOX_SESSION,
        "expires_at": NOW_MS + orders.ORDER_TTL_MS,
    }
    return signing.sign(CONTROL, {"v": 1, "type": "order", "seq": 1, "body": body})


def test_accepts_a_fresh_order_for_this_box() -> None:
    guard = orders.OrderGuard(CONTROL_PUBLIC, BOX_SESSION)

    accepted = guard.check(order(), now_ms=NOW_MS + 1_000)

    assert accepted["body"]["action"] == "drain"


def test_accepts_an_order_29_seconds_late() -> None:
    guard = orders.OrderGuard(CONTROL_PUBLIC, BOX_SESSION)

    accepted = guard.check(order(), now_ms=NOW_MS + orders.ORDER_TTL_MS + 29_000)

    assert accepted["body"]["action"] == "drain"


def test_refuses_an_order_31_seconds_late() -> None:
    guard = orders.OrderGuard(CONTROL_PUBLIC, BOX_SESSION)

    with pytest.raises(ProtocolError) as refused:
        guard.check(order(), now_ms=NOW_MS + orders.ORDER_TTL_MS + orders.CLOCK_SKEW_MS + 1)

    assert refused.value.code == "stale_order"


def test_refuses_an_order_signed_by_another_key() -> None:
    guard = orders.OrderGuard(signing.public_key_text(signing.new_private_key()), BOX_SESSION)

    with pytest.raises(ProtocolError) as refused:
        guard.check(order(), now_ms=NOW_MS)

    assert refused.value.code == "bad_signature"


def test_refuses_an_order_for_another_box() -> None:
    guard = orders.OrderGuard(CONTROL_PUBLIC, signing.public_key_text(signing.new_private_key()))

    with pytest.raises(ProtocolError) as refused:
        guard.check(order(), now_ms=NOW_MS)

    assert refused.value.code == "wrong_recipient"


def test_refuses_the_same_order_twice() -> None:
    guard = orders.OrderGuard(CONTROL_PUBLIC, BOX_SESSION)
    sent = order()
    guard.check(sent, now_ms=NOW_MS)

    with pytest.raises(ProtocolError) as refused:
        guard.check(sent, now_ms=NOW_MS + 5)

    assert refused.value.code == "replayed_order"


def test_refuses_an_unknown_action() -> None:
    guard = orders.OrderGuard(CONTROL_PUBLIC, BOX_SESSION)

    with pytest.raises(ProtocolError) as refused:
        guard.check(order("shell"), now_ms=NOW_MS)

    assert refused.value.code == "bad_field"


@pytest.mark.parametrize("action", ["drain", "restart_engine", "recheck", "load_model"])
def test_accepts_every_action(action: str) -> None:
    guard = orders.OrderGuard(CONTROL_PUBLIC, BOX_SESSION)

    assert guard.check(order(action), now_ms=NOW_MS)["body"]["action"] == action


def test_refuses_an_order_that_lives_longer_than_60_seconds() -> None:
    guard = orders.OrderGuard(CONTROL_PUBLIC, BOX_SESSION)
    body = order()["body"] | {"expires_at": NOW_MS + orders.ORDER_TTL_MS + orders.CLOCK_SKEW_MS + 1}
    long_lived = signing.sign(CONTROL, {"v": 1, "type": "order", "seq": 1, "body": body})

    with pytest.raises(ProtocolError) as refused:
        guard.check(long_lived, now_ms=NOW_MS)

    assert refused.value.code == "stale_order"
