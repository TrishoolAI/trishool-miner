"""The box's current keyset card: the same bytes (so the same digest) until the subject or a
key changes, or until one hour before its not_after; each new card lasts 24 hours."""

import json

from trishool_miner.protocol import keyset

SUBJECT = {"replica": "r", "release": "b"}
SESSION = bytes(32)
DAY = keyset.DAY_MS
HOUR = keyset.HOUR_MS


def current(holder, now, subject=SUBJECT, e2e="E1"):
    return holder.current(subject, now, SESSION, e2e, "RK")


def test_the_same_card_is_served_until_an_hour_before_it_expires() -> None:
    holder = keyset.CardHolder()
    first = current(holder, 1_000_000)

    assert current(holder, 1_000_000 + DAY - HOUR - 1000) == first
    assert current(holder, 1_000_000 + DAY - HOUR) != first


def test_a_new_card_lasts_24_hours_in_seconds() -> None:
    raw = current(keyset.CardHolder(), 5_000_000)

    assert json.loads(raw)["not_after"] == (5_000_000 + DAY) // 1000


def test_a_new_end_to_end_key_or_subject_makes_a_new_card() -> None:
    holder = keyset.CardHolder()
    first = current(holder, 0)

    assert current(holder, 1, e2e="E2") != first
    assert current(holder, 2, subject={"replica": "r", "release": "c"}) != first
