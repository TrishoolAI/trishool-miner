"""The customer attestation card. Both sides use these bytes; the hub copies them.

The card is sorted compact UTF-8 JSON (the same encoding as a signed envelope, which for
this object is JSON Canonicalization Scheme). No floats.
"""

from __future__ import annotations

import base64
import hashlib
import re
from typing import Any

from trishool_miner.protocol.messages import canonical_json

DAY_MS = 24 * 60 * 60 * 1000
HOUR_MS = 60 * 60 * 1000
PURPOSE = "aci.report_data.v1"
E2E_PUBLIC_BYTES = 1184
RECEIPT_PUBLIC_BYTES = 32

_NONCE = re.compile(r"^[0-9a-f]{64}\Z")


def valid_nonce(nonce: str) -> bool:
    """Exactly 64 lowercase hex characters, and not 64 zeroes."""
    return _NONCE.fullmatch(nonce) is not None and nonce != "0" * 64


def nonce_shape_ok(nonce: object) -> bool:
    """64 lowercase hex (64 zeroes included): the only nonce an attest_result may echo."""
    return isinstance(nonce, str) and _NONCE.fullmatch(nonce) is not None


def subject(
    replica: str,
    release: str,
    model_release_id: str | None = None,
    manifest_hash: str | None = None,
) -> dict[str, str]:
    """`replica` and `release` always. The model fields only when the caller has both."""
    out = {"replica": replica, "release": release}
    if model_release_id is not None and manifest_hash is not None:
        out["model_release_id"] = model_release_id
        out["manifest_hash"] = manifest_hash
    return out


def card(
    subject_obj: dict[str, Any],
    not_after: int,
    e2e_key: str,
    receipt_key: str,
) -> dict[str, Any]:
    return {
        "subject": subject_obj,
        "not_after": not_after,
        "e2e_key": e2e_key,
        "receipt_key": receipt_key,
        "tls_public_keys": [],
    }


def card_bytes(
    subject_obj: dict[str, Any],
    not_after: int,
    e2e_key: str,
    receipt_key: str,
) -> bytes:
    return canonical_json(card(subject_obj, not_after, e2e_key, receipt_key))


def _b64url(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _short_id(prefix: str, raw: bytes) -> str:
    return prefix + hashlib.sha256(raw).hexdigest()[:32]


def aci_card(
    subject_obj: dict[str, Any],
    not_after_s: int,
    session_key: bytes,
    e2e_key: str,
    receipt_key: str,
) -> dict[str, Any]:
    """The card as Phala ACI's workload keyset (spec/aci.md section 3.1): `not_after` in Unix
    seconds, `receipt_signing_keys` naming the key that signs receipts (the session key), and
    `e2ee_public_keys` the ML-KEM-768 key sealed requests go to. `e2e_key` and `receipt_key`
    stay for readers of the first card shape; `subject` stays our object."""
    return {
        "subject": subject_obj,
        "not_after": not_after_s,
        "receipt_signing_keys": [
            {
                "key_id": _short_id("ed25519:", session_key),
                "algo": "ed25519",
                "public_key": session_key.hex(),
            }
        ],
        "e2ee_public_keys": [
            {
                "key_id": _short_id("mlkem768:", _b64url(e2e_key)),
                "algo": "mlkem768",
                "public_key": e2e_key,
            }
        ],
        "tls_public_keys": [],
        "e2e_key": e2e_key,
        "receipt_key": receipt_key,
    }


def aci_card_bytes(
    subject_obj: dict[str, Any],
    not_after_s: int,
    session_key: bytes,
    e2e_key: str,
    receipt_key: str,
) -> bytes:
    return canonical_json(aci_card(subject_obj, not_after_s, session_key, e2e_key, receipt_key))


def fingerprint(card_raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(card_raw).hexdigest()


CARD_RENEW_MS = HOUR_MS


class CardHolder:
    """The box's one current card, so every proof and receipt names the same keyset digest.
    It is made again when the subject or the end-to-end key changes, or one hour before
    `not_after` (each new card lasts 24 hours). ACI receipts must name a digest a client
    established, and must be served before that keyset's `not_after`."""

    def __init__(self) -> None:
        self._inputs: tuple[Any, ...] | None = None
        self._raw = b""
        self._not_after_ms = 0

    def current(
        self,
        subject_obj: dict[str, Any],
        now_ms: int,
        session_key: bytes,
        e2e_key: str,
        receipt_key: str,
    ) -> bytes:
        inputs = (canonical_json(subject_obj), session_key, e2e_key, receipt_key)
        if inputs != self._inputs or now_ms >= self._not_after_ms - CARD_RENEW_MS:
            not_after_s = (now_ms + DAY_MS) // 1000
            self._raw = aci_card_bytes(subject_obj, not_after_s, session_key, e2e_key, receipt_key)
            self._inputs = inputs
            self._not_after_ms = not_after_s * 1000
        return self._raw


def statement(keyset_digest: str, nonce: str) -> dict[str, str]:
    return {"keyset_digest": keyset_digest, "nonce": nonce, "purpose": PURPOSE}


def statement_bytes(keyset_digest: str, nonce: str) -> bytes:
    return canonical_json(statement(keyset_digest, nonce))


def report_data(statement_raw: bytes) -> bytes:
    """64 bytes: SHA-256 of the statement, then 32 zero bytes."""
    return hashlib.sha256(statement_raw).digest() + bytes(32)


def gpu_nonce(statement_raw: bytes) -> bytes:
    """32 bytes: SHA-256 of the statement. This is the AttestGpu nonce."""
    return hashlib.sha256(statement_raw).digest()
