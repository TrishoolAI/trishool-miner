"""The `hf_ticket` wrap: the same X25519 + HKDF + AES-GCM as `weights_key`, with its own label,
so a wrapped data key and a wrapped ticket never open as each other."""

from __future__ import annotations

import pytest

from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.weights import (
    WeightsError,
    unwrap_key,
    unwrap_ticket,
    wrap_key,
    wrap_ticket,
)

TICKET = "eyJhbGciOiJFUzI1NiJ9.eyJzdWIiOiJ0cmlzaG9vbCJ9.c2ln"


def test_a_ticket_unwraps_with_the_box_key() -> None:
    keys = BoxKeys.generate()
    wrapped = wrap_ticket(TICKET, keys.kex_pubkey, "rel-1")

    assert unwrap_ticket(wrapped, keys.exchange, keys.kex_pubkey, "rel-1") == TICKET


def test_a_ticket_for_another_release_does_not_open() -> None:
    keys = BoxKeys.generate()
    wrapped = wrap_ticket(TICKET, keys.kex_pubkey, "rel-1")

    with pytest.raises(WeightsError) as err:
        unwrap_ticket(wrapped, keys.exchange, keys.kex_pubkey, "rel-2")

    assert err.value.code == "ticket_unwrap_failed"


def test_a_ticket_for_another_box_does_not_open() -> None:
    keys, other = BoxKeys.generate(), BoxKeys.generate()
    wrapped = wrap_ticket(TICKET, other.kex_pubkey, "rel-1")

    with pytest.raises(WeightsError):
        unwrap_ticket(wrapped, keys.exchange, keys.kex_pubkey, "rel-1")


def test_a_wrapped_data_key_never_opens_as_a_ticket() -> None:
    keys = BoxKeys.generate()
    wrapped = wrap_key(b"k" * 32, keys.kex_pubkey, "rel-1")

    with pytest.raises(WeightsError):
        unwrap_ticket(wrapped, keys.exchange, keys.kex_pubkey, "rel-1")


def test_a_wrapped_ticket_never_opens_as_a_data_key() -> None:
    keys = BoxKeys.generate()
    wrapped = wrap_ticket("x" * 32, keys.kex_pubkey, "rel-1")

    with pytest.raises(WeightsError):
        unwrap_key(wrapped, keys.exchange, keys.kex_pubkey, "rel-1")
