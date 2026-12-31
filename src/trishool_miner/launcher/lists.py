"""The two lists a launcher keeps: the admins whose passkeys count, and the engines it may run.
The root key signs every engine list and the first admin list. A later admin list is signed by the
root, or by one admin on the list before it, which it names by hash. Versions only go up."""

import re
from collections.abc import Mapping
from typing import Any

from trishool_miner.launcher.orders import DIGEST_REF_RE, RELEASE_ID_RE, OrderError, positive_int
from trishool_miner.launcher.permits import admins_in, check_assertion, digest, load_passkey
from trishool_miner.protocol import signing
from trishool_miner.protocol.errors import ProtocolError
from trishool_miner.protocol.messages import canonical_json

ADMIN_LIST = "admin_list"
ENGINE_LIST = "engine_list"
MIN_ADMINS = 2
MAX_ADMINS = 16
MAX_ENGINES = 64
SHA256_RE = re.compile(r"[0-9a-f]{64}")
ADMIN_LIST_FIELDS = {"kind", "version", "prev_hash", "admins"}
ENGINE_LIST_FIELDS = {"kind", "version", "engines"}
ADMIN_TEXTS = ("id", "name", "alg", "public_key", "rp_id")
SignedList = Mapping[str, Any]


def version_of(signed: SignedList | None) -> int:
    """0: the launcher holds no such list yet."""
    return 0 if signed is None else int(signed["version"])


def check_admin_list(signed: Any, current: SignedList | None, root_key: str) -> None:
    """Refuse unless the list may replace `current`."""
    if not isinstance(signed, dict) or set(signed) != ADMIN_LIST_FIELDS | {"signed_by"}:
        raise OrderError("bad_order")
    body = _without(signed, "signed_by")
    check_admin_list_shape(body)
    signed_by = signed["signed_by"]
    if not isinstance(signed_by, dict) or set(signed_by) not in (
        {"root"},
        {"admin_id", "webauthn"},
    ):
        raise OrderError("bad_order")
    version, held = body["version"], version_of(current)
    if "root" in signed_by:
        if version <= held:
            raise OrderError("admin_list_bad_version")
        _check_root(root_key, body, signed_by["root"], "admin_list_bad_signature")
        return
    if version == 1:
        raise OrderError("admin_list_bad_signature")
    if current is None or version != held + 1:
        raise OrderError("admin_list_bad_version")
    if body["prev_hash"] != digest(_without(current, "signed_by")).hex():
        raise OrderError("admin_list_bad_prev_hash")
    if len(body["admins"]) < MIN_ADMINS:
        raise OrderError("admin_list_too_small")
    if not isinstance(signed_by["admin_id"], str):
        raise OrderError("bad_order")
    signer = admins_in(current).get(signed_by["admin_id"])
    if signer is None:
        raise OrderError("admin_unknown")
    check_assertion(signed_by["webauthn"], signer, digest(body))


def check_engine_list(signed: Any, current: SignedList | None, root_key: str) -> None:
    """Refuse unless the root signed the list and it is newer than `current`."""
    if not isinstance(signed, dict) or set(signed) != ENGINE_LIST_FIELDS | {"sig"}:
        raise OrderError("bad_order")
    body = _without(signed, "sig")
    check_engine_list_shape(body)
    if body["version"] <= version_of(current):
        raise OrderError("engine_list_bad_version")
    _check_root(root_key, body, signed["sig"], "engine_list_bad_signature")


def check_engine_listed(image: str, engine_list: SignedList | None) -> None:
    if engine_list is None:
        raise OrderError("engine_list_missing")
    if image not in {engine["image"] for engine in engine_list["engines"]}:
        raise OrderError("engine_not_listed")


def check_admin_list_shape(body: Mapping[str, Any]) -> None:
    """The list without its signature."""
    _check_head(body, ADMIN_LIST, ADMIN_LIST_FIELDS)
    admins, prev_hash = body["admins"], body["prev_hash"]
    if not isinstance(prev_hash, str) or not SHA256_RE.fullmatch(prev_hash):
        raise OrderError("bad_order")
    if not isinstance(admins, list) or len(admins) > MAX_ADMINS:
        raise OrderError("bad_order")
    if not all(_is_admin(admin) for admin in admins):
        raise OrderError("bad_order")
    # One person, or one passkey, listed twice would pass for two admins.
    for name in ("id", "public_key"):
        if len({admin[name] for admin in admins}) != len(admins):
            raise OrderError("bad_order")


def check_engine_list_shape(body: Mapping[str, Any]) -> None:
    """The list without its signature."""
    _check_head(body, ENGINE_LIST, ENGINE_LIST_FIELDS)
    engines = body["engines"]
    if not isinstance(engines, list) or len(engines) > MAX_ENGINES:
        raise OrderError("bad_order")
    if not all(_is_engine(engine) for engine in engines):
        raise OrderError("bad_order")


def _check_head(body: Mapping[str, Any], kind: str, fields: set[str]) -> None:
    if set(body) != fields or body["kind"] != kind or not positive_int(body["version"]):
        raise OrderError("bad_order")


def _is_admin(admin: Any) -> bool:
    if not isinstance(admin, dict) or set(admin) != {*ADMIN_TEXTS, "origins"}:
        return False
    origins = admin["origins"]
    if not isinstance(origins, list) or not origins:
        return False
    texts = [*(admin[name] for name in ADMIN_TEXTS), *origins]
    if not all(isinstance(text, str) and text for text in texts) or admin["alg"] != "ES256":
        return False
    try:
        load_passkey(admin["public_key"])
    except ValueError:
        return False
    return True


def _is_engine(engine: Any) -> bool:
    return (
        isinstance(engine, dict)
        and set(engine) == {"release_id", "image"}
        and all(isinstance(value, str) for value in engine.values())
        and RELEASE_ID_RE.fullmatch(engine["release_id"]) is not None
        and DIGEST_REF_RE.fullmatch(engine["image"]) is not None
    )


def _check_root(root_key: str, body: Mapping[str, Any], signature: Any, code: str) -> None:
    digest(body)  # refuses a list with no canonical bytes
    try:
        signing.verify_bytes(root_key, canonical_json(body), signature)
    except ProtocolError:
        raise OrderError(code) from None


def _without(signed: SignedList, name: str) -> dict[str, Any]:
    return {key: value for key, value in signed.items() if key != name}
