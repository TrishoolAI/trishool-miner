"""More than one admin may sign launcher orders: the compose pins a comma-separated list of order
public keys, and the launcher obeys an order signed by any one of them. Adding a key later is a
new release. A key list that does not parse stops the launcher at start (fail closed)."""

from typing import Any

import pytest

from trishool_miner.launcher.orders import OrderError, check_order, make_order, order_keys
from trishool_miner.protocol import signing

NOW_MS = 1_797_000_000_000
LAUNCHER_ID = "launcher-a"
FIRST = signing.private_key_from_bytes(bytes(range(32)))
SECOND = signing.private_key_from_bytes(bytes(range(1, 33)))
STRANGER = signing.private_key_from_bytes(bytes(range(2, 34)))
KEYS = (signing.public_key_text(FIRST), signing.public_key_text(SECOND))


def signed_by(key: Any) -> dict[str, Any]:
    body = {"kind": "training_open", "seq": 5, "to": LAUNCHER_ID, "expires_at": NOW_MS + 60_000}
    return make_order(key, body)


def check(signed: dict[str, Any]) -> dict[str, Any]:
    return check_order(signed, KEYS, LAUNCHER_ID, last_seq=4, now_ms=NOW_MS)


def test_an_order_signed_by_a_key_not_on_the_list_is_refused() -> None:
    with pytest.raises(OrderError) as caught:
        check(signed_by(STRANGER))

    assert caught.value.code == "bad_signature"


@pytest.mark.parametrize("admin", [FIRST, SECOND])
def test_an_order_signed_by_any_listed_admin_is_obeyed(admin: Any) -> None:
    assert check(signed_by(admin))["kind"] == "training_open"


def test_the_compose_value_lists_keys_separated_by_commas() -> None:
    assert order_keys(f" {KEYS[0]} ,{KEYS[1]}") == KEYS


def test_one_key_alone_is_still_a_list() -> None:
    assert order_keys(KEYS[0]) == KEYS[:1]


@pytest.mark.parametrize(
    "text",
    ["", " , ", f"{KEYS[0]},", f"{KEYS[0]},{KEYS[0]}", f"{KEYS[0]},not-a-key"],
    ids=["empty", "only-commas", "empty-entry", "repeated", "not-a-key"],
)
def test_a_key_list_that_does_not_parse_is_refused(text: str) -> None:
    with pytest.raises(ValueError):
        order_keys(text)


def test_one_key_passed_as_text_instead_of_a_list_is_a_programming_error() -> None:
    with pytest.raises(TypeError):
        check_order(signed_by(FIRST), KEYS[0], LAUNCHER_ID, last_seq=4, now_ms=NOW_MS)
