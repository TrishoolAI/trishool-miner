import pytest

from trishool_miner.protocol import orders, signing
from trishool_miner.protocol.errors import ProtocolError

CONTROL = signing.new_private_key()
CONTROL_PUBLIC = signing.public_key_text(CONTROL)
BOX_SESSION = signing.public_key_text(signing.new_private_key())
NOW_MS = 1_800_000_000_000


def order() -> dict:
    return orders.make_order(CONTROL, seq=1, action="drain", to=BOX_SESSION, now_ms=NOW_MS, args={})


def test_accepts_a_fresh_order_for_this_box() -> None:
    guard = orders.OrderGuard(CONTROL_PUBLIC, BOX_SESSION)

    accepted = guard.check(order(), now_ms=NOW_MS + 1_000)

    assert accepted["body"]["action"] == "drain"


def test_refuses_an_order_older_than_60_seconds() -> None:
    guard = orders.OrderGuard(CONTROL_PUBLIC, BOX_SESSION)

    with pytest.raises(ProtocolError) as refused:
        guard.check(order(), now_ms=NOW_MS + orders.ORDER_TTL_MS + 1)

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
    with pytest.raises(ProtocolError) as refused:
        orders.make_order(CONTROL, seq=1, action="shell", to=BOX_SESSION, now_ms=NOW_MS, args={})

    assert refused.value.code == "bad_field"
