"""Orders a person approved with a passkey and the platform signed (v2). The platform signs the
order; an admin's permit (permits.py) goes with it when the order starts or changes what runs.
Closing training and wiping its scratch need the platform alone; a new list (lists.py) carries its
own signatures. A launcher whose compose pins no root key or no platform key refuses every v2
order."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from trishool_miner.launcher.counter import Memory
from trishool_miner.launcher.known_test_keys import trusted_order_keys
from trishool_miner.launcher.lists import (
    ADMIN_LIST,
    ENGINE_LIST,
    SHA256_RE,
    check_admin_list,
    check_engine_list,
    check_engine_listed,
    version_of,
)
from trishool_miner.launcher.orders import (
    ENGINE_RELEASE,
    ENGINE_RESTART,
    TRAINING_CLOSE,
    TRAINING_OPEN,
    TRAINING_WIPE,
    Fields,
    OrderError,
    check_address,
    check_order,
    check_shape,
    positive_int,
)
from trishool_miner.launcher.permits import UUID_RE, admins_in, check_permit, digest
from trishool_miner.protocol import signing
from trishool_miner.protocol.errors import ProtocolError

VERSION = 2
KEEP = 64  # ended jobs and used permits, newest kept; a box starts at most 6 jobs a day
KIND_FIELDS: dict[str, Fields] = {
    TRAINING_OPEN: (frozenset({"job_id", "permit_hash"}), frozenset()),
    TRAINING_CLOSE: (frozenset({"job_id", "final"}), frozenset({"permit_issued_at"})),
    TRAINING_WIPE: (frozenset(), frozenset()),
    ENGINE_RELEASE: (
        frozenset({"release_id", "image", "permit_hash"}),
        frozenset({"ready_timeout_s"}),
    ),
    ENGINE_RESTART: (frozenset({"permit_hash"}), frozenset()),
    ADMIN_LIST: (frozenset({"list"}), frozenset()),
    ENGINE_LIST: (frozenset({"list"}), frozenset()),
}


@dataclass(frozen=True)
class Pins:
    """The public keys the compose pins. `root_key` "" or no `platform_keys`: v2 is off."""

    order_keys: tuple[str, ...]
    root_key: str = ""
    platform_keys: tuple[str, ...] = ()


def read_pins(environ: Mapping[str, str]) -> Pins:
    """ValueError on any doubt, so the launcher stops at start. A key in two roles would let one
    holder play both, so it is refused too."""
    order_keys = trusted_order_keys(environ["TRISHOOL_LAUNCHER_ORDER_PUBKEY"])
    root = environ.get("TRISHOOL_LAUNCHER_ROOT_PUBKEY")
    platform = environ.get("TRISHOOL_LAUNCHER_PLATFORM_PUBKEY")
    root_keys = () if root is None else trusted_order_keys(root)
    platform_keys = () if platform is None else trusted_order_keys(platform)
    if len(root_keys) > 1:
        raise ValueError("root key: exactly one")
    every = [*order_keys, *root_keys, *platform_keys]
    if len(set(every)) != len(every):
        raise ValueError("launcher keys: one key may not have two roles")
    return Pins(order_keys, "".join(root_keys), platform_keys)


def is_v2(signed: Any) -> bool:
    return isinstance(signed, dict) and type(signed.get("v")) is int and signed["v"] == VERSION


def check(signed: Any, pins: Pins, memory: Memory, now_ms: int) -> dict[str, Any]:
    """The order, hand-signed (v1) or v2, if the launcher may obey it; else OrderError. With a
    root key pinned, neither kind can run an engine the root did not list."""
    if is_v2(signed):
        order = _check_v2(signed, pins, memory, now_ms)
    else:
        order = check_order(
            signed, pins.order_keys, memory.launcher_id, last_seq=memory.seq, now_ms=now_ms
        )
    if order["kind"] == ENGINE_RELEASE and pins.root_key:
        check_engine_listed(order["image"], memory.engine_list)
    return order


def after(memory: Memory, order: Mapping[str, Any]) -> Memory:
    """What the launcher must remember once it obeys `order`."""
    memory = replace(memory, seq=order["seq"])
    if order.get("final"):
        memory = replace(
            memory,
            ended_jobs=_add(memory.ended_jobs, order["job_id"]),
            ended_before=max(memory.ended_before, order["permit_issued_at"]),
        )
    if order["kind"] in (ENGINE_RELEASE, ENGINE_RESTART) and "permit_hash" in order:
        memory = replace(memory, used_permits=_add(memory.used_permits, order["permit_hash"]))
    if order["kind"] == ADMIN_LIST:
        memory = replace(memory, admin_list=order["list"])
    if order["kind"] == ENGINE_LIST:
        memory = replace(memory, engine_list=order["list"])
    return memory


def _add(kept: tuple[str, ...], new: str) -> tuple[str, ...]:
    return (*(value for value in kept if value != new), new)[-KEEP:]


def _check_v2(envelope: dict[str, Any], pins: Pins, memory: Memory, now_ms: int) -> dict[str, Any]:
    if not pins.root_key or not pins.platform_keys:
        raise OrderError("v2_not_configured")
    order = envelope.get("order")
    if not isinstance(order, dict):
        raise OrderError("bad_order")
    check_shape(order, KIND_FIELDS)
    needs_permit = "permit_hash" in order
    expected = {"v", "order", "sig"} | ({"permit"} if needs_permit else set())
    if set(envelope) != expected or not _is_shaped(order):
        raise OrderError("bad_order")
    _check_platform(order, envelope["sig"], pins.platform_keys)
    check_address(order, memory.launcher_id, last_seq=memory.seq, now_ms=now_ms)
    if needs_permit:
        admins = admins_in(memory.admin_list) if memory.admin_list else {}
        check_permit(envelope["permit"], order, admins, version_of(memory.admin_list), now_ms)
    if order["kind"] == ADMIN_LIST:
        check_admin_list(order["list"], memory.admin_list, pins.root_key)
    if order["kind"] == ENGINE_LIST:
        check_engine_list(order["list"], memory.engine_list, pins.root_key)
    if order["kind"] == TRAINING_OPEN and (
        order["job_id"] in memory.ended_jobs
        # The list forgets its oldest job; this one number never goes back.
        or envelope["permit"]["body"]["issued_at"] <= memory.ended_before
    ):
        raise OrderError("job_ended")
    if order["kind"] != TRAINING_OPEN and order.get("permit_hash") in memory.used_permits:
        raise OrderError("permit_used")
    return order


def _is_shaped(order: Mapping[str, Any]) -> bool:
    if "job_id" in order and not _is_text(order["job_id"], UUID_RE):
        return False
    if "permit_hash" in order and not _is_text(order["permit_hash"], SHA256_RE):
        return False
    final = order.get("final", False)
    if not isinstance(final, bool) or final != ("permit_issued_at" in order):
        return False
    return not final or positive_int(order["permit_issued_at"])


def _is_text(value: Any, pattern: re.Pattern[str]) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _check_platform(order: Mapping[str, Any], signature: Any, keys: Sequence[str]) -> None:
    digest(order)  # refuses an order with no canonical bytes before any key sees it
    for key in keys:
        try:
            signing.verify_bytes(key, signing.canonical(dict(order)), signature)
        except ProtocolError:
            continue
        return
    raise OrderError("bad_signature")
