"""Order keys the launcher never trusts: their private halves are fixed seeds in this repo's tests,
or come from words written there, so anyone can read them and sign orders. A compose that lists
one stops the launcher at start (fail closed). The list is the one place for these keys; a test
checks it covers every fixed seed the tests sign with."""

import hashlib

from trishool_miner.launcher.orders import order_keys
from trishool_miner.protocol import signing

SEEDS = (
    bytes(range(32)),
    bytes(range(1, 33)),
    bytes(range(2, 34)),
    bytes(32),
    # tests/vectors/launcher_order_v2.py
    *(
        hashlib.sha256(f"trishool launcher_order_v2 test key {name}".encode()).digest()
        for name in ("root", "platform", "platform-next", "admin-order", "stranger")
    ),
)
KNOWN_TEST_KEYS = frozenset(
    signing.public_key_text(signing.private_key_from_bytes(seed)) for seed in SEEDS
)


def trusted_order_keys(text: str) -> tuple[str, ...]:
    """order_keys, refusing any key whose private half is a public test seed."""
    keys = order_keys(text)
    if any(key in KNOWN_TEST_KEYS for key in keys):
        raise ValueError("order keys: the compose trusts a known test key")
    return keys
