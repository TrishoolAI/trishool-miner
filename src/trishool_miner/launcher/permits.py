"""Job permits: what an admin approved with a passkey (WebAuthn, ES256). A permit names one box and
one job or engine change, and lives for a short time. This module checks a permit against the
order that uses it and against the admins this box knows. Every doubt is a refusal."""

import hashlib
import hmac
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec

from trishool_miner.launcher.orders import (
    DIGEST_REF_RE,
    ENGINE_RELEASE,
    ENGINE_RESTART,
    RELEASE_ID_RE,
    TRAINING_OPEN,
    OrderError,
    positive_int,
)
from trishool_miner.protocol import signing
from trishool_miner.protocol.errors import ProtocolError
from trishool_miner.protocol.messages import canonical_json

TRAINING_PERMIT = "training_permit"
ENGINE_PERMIT = "engine_permit"
ACTIONS = {ENGINE_RELEASE: "release", ENGINE_RESTART: "restart"}
MAX_LIFE_MS = {TRAINING_PERMIT: 7 * 24 * 3600_000, ENGINE_PERMIT: 3600_000}
CLOCK_SLACK_MS = 120_000  # how far a box's clock may run behind the platform's
UUID_RE = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
COMMON = frozenset({"kind", "to", "not_after", "issued_at", "admin_id", "list_version"})
TRAINING_FIELDS = COMMON | {"job_id", "owner"}
ENGINE_FIELDS = {
    "release": COMMON | {"action", "release_id", "image"},
    "restart": COMMON | {"action"},
}
ASSERTION_FIELDS = {"authenticator_data", "client_data_json", "signature"}
# Authenticator data: the RP id's hash (32 bytes), one flags byte, a 4-byte sign counter.
MIN_AUTHENTICATOR_DATA = 37
USER_PRESENT = 0x01
USER_VERIFIED = 0x04


@dataclass(frozen=True)
class Admin:
    admin_id: str
    public_key: str
    rp_id: str
    origins: tuple[str, ...]


def admins_in(admin_list: Mapping[str, Any]) -> dict[str, Admin]:
    return {
        entry["id"]: Admin(
            entry["id"], entry["public_key"], entry["rp_id"], tuple(entry["origins"])
        )
        for entry in admin_list["admins"]
    }


def digest(value: Any) -> bytes:
    """SHA-256 of a JSON value's canonical bytes; a value with none (NaN, half a character) is
    refused."""
    try:
        return hashlib.sha256(canonical_json(value)).digest()
    except ValueError:
        raise OrderError("bad_order") from None


def check_permit(
    permit: Any,
    order: Mapping[str, Any],
    admins: Mapping[str, Admin],
    list_version: int,
    now_ms: int,
) -> None:
    """Refuse unless a listed admin approved exactly this order with a passkey."""
    if not isinstance(permit, dict) or set(permit) != {"body", "webauthn"}:
        raise OrderError("bad_order")
    body = permit["body"]
    _check_shape(body)
    challenge = digest(body)
    if not hmac.compare_digest(challenge.hex(), order["permit_hash"]) or not _matches(body, order):
        raise OrderError("permit_mismatch")
    life_ms = body["not_after"] - body["issued_at"]
    is_live = body["issued_at"] - CLOCK_SLACK_MS <= now_ms <= body["not_after"]
    if not is_live or life_ms > MAX_LIFE_MS[body["kind"]]:
        raise OrderError("permit_expired")
    if body["list_version"] > list_version:
        raise OrderError("admin_list_behind")
    admin = admins.get(body["admin_id"])
    if admin is None:
        raise OrderError("admin_unknown")
    check_assertion(permit["webauthn"], admin, challenge)


def check_assertion(assertion: Any, admin: Admin, challenge: bytes) -> None:
    """A WebAuthn assertion by this admin's passkey over `challenge`. The sign counter is ignored:
    synced passkeys always report 0."""
    if (
        not isinstance(assertion, dict)
        or set(assertion) != ASSERTION_FIELDS
        or not all(isinstance(value, str) for value in assertion.values())
    ):
        raise OrderError("bad_order")
    client_data = _bytes(assertion["client_data_json"], "permit_bad_challenge")
    authenticator_data = _bytes(assertion["authenticator_data"], "permit_bad_rp")
    signature = _bytes(assertion["signature"], "permit_bad_signature")
    _check_client_data(client_data, admin, challenge)
    _check_authenticator_data(authenticator_data, admin)
    signed = authenticator_data + hashlib.sha256(client_data).digest()
    try:
        load_passkey(admin.public_key).verify(signature, signed, ec.ECDSA(hashes.SHA256()))
    except (InvalidSignature, ValueError):
        raise OrderError("permit_bad_signature") from None


def load_passkey(text: str) -> ec.EllipticCurvePublicKey:
    """An uncompressed P-256 point (65 bytes); ValueError when it is not one."""
    try:
        raw = signing.from_text(text)
    except ProtocolError:
        raise ValueError("passkey: not base64url") from None
    if len(raw) != 65:
        raise ValueError("passkey: not an uncompressed P-256 point")
    return ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), raw)


def _check_client_data(raw: bytes, admin: Admin, challenge: bytes) -> None:
    try:
        client_data = json.loads(raw)
    except ValueError:
        raise OrderError("permit_bad_challenge") from None
    if (
        not isinstance(client_data, dict)
        or client_data.get("type") != "webauthn.get"
        or client_data.get("challenge") != signing.to_text(challenge)
    ):
        raise OrderError("permit_bad_challenge")
    is_framed = client_data.get("crossOrigin", False) is not False  # inside another site's page
    if client_data.get("origin") not in admin.origins or is_framed:
        raise OrderError("permit_bad_origin")


def _check_authenticator_data(raw: bytes, admin: Admin) -> None:
    if (
        len(raw) < MIN_AUTHENTICATOR_DATA
        or raw[:32] != hashlib.sha256(admin.rp_id.encode()).digest()
    ):
        raise OrderError("permit_bad_rp")
    if not raw[32] & USER_PRESENT or not raw[32] & USER_VERIFIED:
        raise OrderError("permit_no_user_check")


def _matches(body: Mapping[str, Any], order: Mapping[str, Any]) -> bool:
    if body["to"] != order["to"]:
        return False
    if order["kind"] == TRAINING_OPEN:
        return body["kind"] == TRAINING_PERMIT and body["job_id"] == order["job_id"]
    if body["kind"] != ENGINE_PERMIT or body["action"] != ACTIONS[order["kind"]]:
        return False
    return order["kind"] == ENGINE_RESTART or (
        body["release_id"] == order["release_id"] and body["image"] == order["image"]
    )


def _check_shape(body: Any) -> None:
    if not isinstance(body, dict):
        raise OrderError("bad_order")
    kind, action = body.get("kind"), body.get("action")
    if kind == TRAINING_PERMIT:
        fields = TRAINING_FIELDS
    elif kind == ENGINE_PERMIT and action in ("release", "restart"):
        fields = ENGINE_FIELDS[action]
    else:
        raise OrderError("bad_order")
    numbers = {"not_after", "issued_at", "list_version"}
    if set(body) != fields or not all(positive_int(body[name]) for name in numbers):
        raise OrderError("bad_order")
    if not all(isinstance(body[name], str) and body[name] for name in fields - numbers):
        raise OrderError("bad_order")
    if kind == TRAINING_PERMIT and not UUID_RE.fullmatch(body["job_id"]):
        raise OrderError("bad_order")
    if action == "release" and not (
        DIGEST_REF_RE.fullmatch(body["image"]) and RELEASE_ID_RE.fullmatch(body["release_id"])
    ):
        raise OrderError("bad_order")


def _bytes(text: str, code: str) -> bytes:
    try:
        return signing.from_text(text)
    except ProtocolError:
        raise OrderError(code) from None
