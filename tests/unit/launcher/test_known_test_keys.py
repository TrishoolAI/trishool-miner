"""The launcher refuses to start when its compose trusts a key whose private half is a fixed
seed from this repo's tests: anyone can read the seed and sign orders with it. The list lives
in one place (launcher/known_test_keys.py) and must cover every fixed seed the tests use."""

import json
import re
from pathlib import Path

import pytest

from trishool_miner.bootstrap.release import PRODUCTION_ORDER_KEYS
from trishool_miner.launcher.known_test_keys import KNOWN_TEST_KEYS, SEEDS, trusted_order_keys
from trishool_miner.protocol import signing

REPO = Path(__file__).resolve().parents[3]
# A key built from a literal seed in a test: bytes(range(a, b)) or bytes(n).
LITERAL_SEED = re.compile(
    r"(?:private_key_from_bytes|from_private_bytes)\(\s*bytes\((range\(\d+(?:,\s*\d+)?\)|\d+)\)\s*\)"
)
OUR_KEYS = ",".join(PRODUCTION_ORDER_KEYS)


def seed_of(argument: str) -> bytes:
    if argument.startswith("range("):
        bounds = [int(part) for part in argument[6:-1].split(",")]
        return bytes(range(*bounds))
    return bytes(int(argument))


def literal_seeds() -> set[bytes]:
    texts = (path.read_text() for path in (REPO / "tests").rglob("*.py"))
    return {seed_of(found) for text in texts for found in LITERAL_SEED.findall(text)}


def test_every_fixed_seed_the_tests_sign_with_is_on_the_list() -> None:
    assert literal_seeds()
    assert literal_seeds() <= set(SEEDS)


def test_the_list_holds_the_public_keys_of_those_seeds() -> None:
    expected = {signing.public_key_text(signing.private_key_from_bytes(seed)) for seed in SEEDS}

    assert frozenset(expected) == KNOWN_TEST_KEYS


def test_every_key_of_the_shared_order_vectors_is_on_the_list() -> None:
    """The vectors' script derives its keys from words anyone can read."""
    box = json.loads((REPO / "tests/vectors/launcher_order_v2.json").read_text())["box"]

    assert {*box["root_keys"], *box["platform_keys"], *box["admin_order_keys"]} <= KNOWN_TEST_KEYS


@pytest.mark.parametrize("key", sorted(KNOWN_TEST_KEYS))
def test_a_compose_trusting_a_test_key_is_refused(key: str) -> None:
    with pytest.raises(ValueError, match="known test key"):
        trusted_order_keys(f"{OUR_KEYS},{key}")


def test_a_compose_trusting_only_real_keys_is_kept() -> None:
    assert trusted_order_keys(OUR_KEYS) == PRODUCTION_ORDER_KEYS


def test_a_list_that_does_not_parse_is_still_refused() -> None:
    with pytest.raises(ValueError):
        trusted_order_keys("not-a-key")
