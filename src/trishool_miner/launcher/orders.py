"""Signed launcher orders (box launcher). An order is a JSON object signed with the
admin order key (Ed25519 over its canonical bytes, `sig` left out). The launcher obeys one only
when it is signed by one of the keys pinned in its compose (a comma-separated list), names this
launcher, is fresh, has a seq higher than any obeyed before, and carries exactly the fields its
kind allows. Fail closed. These are the hand-signed (v1) orders; orders_v2.py checks the ones a
passkey approved and the platform signed, with the same shape and address rules."""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.protocol import signing
from trishool_miner.protocol.errors import ProtocolError

ENGINE_RELEASE = "engine_release"
ENGINE_RESTART = "engine_restart"
TRAINING_OPEN = "training_open"
TRAINING_CLOSE = "training_close"
TRAINING_WIPE = "training_wipe"  # v2 only
# The longest an order may live: signed on an admin's machine, carried to the box, then obeyed.
MAX_TTL_MS = 15 * 60_000
DIGEST_REF_RE = re.compile(r"^[a-z0-9][a-z0-9._/:-]*@sha256:[0-9a-f]{64}$")
RELEASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
READY_TIMEOUT_RANGE_S = (60, 7200)
COMMON = frozenset({"kind", "seq", "to", "expires_at"})
Fields = tuple[frozenset[str], frozenset[str]]  # required, optional
KIND_FIELDS: dict[str, Fields] = {
    ENGINE_RELEASE: (frozenset({"release_id", "image"}), frozenset({"ready_timeout_s"})),
    ENGINE_RESTART: (frozenset(), frozenset()),
    TRAINING_OPEN: (frozenset(), frozenset()),
    TRAINING_CLOSE: (frozenset(), frozenset()),
}


class OrderError(ValueError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def order_keys(text: str) -> tuple[str, ...]:
    """The admin order public keys pinned in the compose. Any doubt: ValueError, so the launcher
    stops at start rather than obeying the wrong keys."""
    keys = tuple(part.strip() for part in text.split(","))
    if not keys or any(not key for key in keys) or len(set(keys)) != len(keys):
        raise ValueError("order keys: a comma-separated list of distinct keys")
    for key in keys:
        signing.load_public_key(key)
    return keys


def make_order(key: Ed25519PrivateKey, body: dict[str, Any]) -> dict[str, Any]:
    return signing.sign(key, body)


def check_order(
    signed: Any, public_keys: Sequence[str], launcher_id: str, *, last_seq: int, now_ms: int
) -> dict[str, Any]:
    """The order without its `sig`, if the launcher may obey it; else OrderError."""
    if isinstance(public_keys, str):
        # A lone key would be read letter by letter and silently refuse every order.
        raise TypeError("public_keys must be a list of keys, not one key as text")
    if not isinstance(signed, dict):
        raise OrderError("bad_order")
    if not any(_signed_by(key, signed) for key in public_keys):
        raise OrderError("bad_signature")
    order = {key: value for key, value in signed.items() if key != "sig"}
    check_shape(order, KIND_FIELDS)
    check_address(order, launcher_id, last_seq=last_seq, now_ms=now_ms)
    return order


def check_address(
    order: Mapping[str, Any], launcher_id: str, *, last_seq: int, now_ms: int
) -> None:
    """For this launcher, fresh, and newer than any order it obeyed."""
    if order["to"] != launcher_id:
        raise OrderError("not_this_launcher")
    if not now_ms <= order["expires_at"] <= now_ms + MAX_TTL_MS:
        raise OrderError("expired")
    if order["seq"] <= last_seq:
        raise OrderError("replay")


def _signed_by(public_key: str, signed: dict[str, Any]) -> bool:
    try:
        signing.verify(public_key, signed)
    except ProtocolError:
        return False
    return True


def check_shape(order: Mapping[str, Any], kinds: Mapping[str, Fields]) -> None:
    kind = order.get("kind")
    if not isinstance(kind, str) or kind not in kinds:
        raise OrderError("bad_order")
    required, optional = kinds[kind]
    keys = set(order)
    if not (COMMON | required) <= keys or not keys <= COMMON | required | optional:
        raise OrderError("bad_order")
    if not positive_int(order["seq"]) or not positive_int(order["expires_at"]):
        raise OrderError("bad_order")
    if not isinstance(order["to"], str):
        raise OrderError("bad_order")
    if kind == ENGINE_RELEASE:
        if not isinstance(order["image"], str) or not DIGEST_REF_RE.match(order["image"]):
            raise OrderError("bad_order")
        if not isinstance(order["release_id"], str) or not RELEASE_ID_RE.match(order["release_id"]):
            raise OrderError("bad_order")
        low, high = READY_TIMEOUT_RANGE_S
        timeout = order.get("ready_timeout_s", low)
        if not positive_int(timeout) or not low <= timeout <= high:
            raise OrderError("bad_order")


def positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1
