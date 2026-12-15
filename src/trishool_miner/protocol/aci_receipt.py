"""Per-request receipts in Phala ACI's format (spec/aci.md section 7, `api_version: aci/1`),
signed next to the v2 receipt for the same request so `@phala/aci-verifier`'s `verifyReceipt`
reads it as written.

The document is the spec's receipt: Ed25519 by the session key (the one key in the keyset's
`receipt_signing_keys`) over the JCS form of the document without `signature`, signature as
lowercase hex. It names the keyset card current when the box took the request.

Every hash in it is made here, inside the box, over bytes the box saw. So:
- `request.received` covers the request the box processed: for a plain request the body the
  platform passed on (the box never sees the customer's own bytes); for a sealed request the
  plaintext the box opened, which the customer made.
- `response.returned` is left out: the platform frames the answer the customer receives, so the
  box can't hash those bytes. The answer hash is `trishool.answer` instead (v2's resp_sha256).
- `trishool.gateway_request` repeats the platform's hash of the customer's bytes for a plain
  request. The platform says so; the box can't check it.
- `trishool.receipt_v2` is the SHA-256 of the v2 receipt (as signed, JCS), tying the two.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from . import signing
from .messages import canonical_json

API_VERSION = "aci/1"
_HEX64 = re.compile(r"^[0-9a-f]{64}\Z")


def _hash_label(hex_digest: str) -> str:
    return "sha256:" + hex_digest


def receipt_sha256(receipt: dict[str, Any]) -> str:
    """SHA-256 (hex) of a whole signed receipt's JCS form."""
    return hashlib.sha256(canonical_json(receipt)).hexdigest()


def build_aci_receipt(
    *,
    v2: dict[str, Any],
    chat_id: str | None,
    model: str | None,
    keyset_digest: str,
    served_at_s: int,
    received_sha256: str,
    gateway_req_sha256: str | None,
    answer_sha256: str,
    server_id: str,
    attestation_id: str,
    private_key: Ed25519PrivateKey,
) -> dict[str, Any]:
    """`v2` is the signed v2 receipt for the same request: its receipt id, endpoint and method are
    reused, and its hash goes in `trishool.receipt_v2`."""
    events: list[dict[str, Any]] = [
        {"type": "request.received", "body_hash": _hash_label(received_sha256)},
    ]
    if gateway_req_sha256 is not None and _HEX64.fullmatch(gateway_req_sha256):
        events.append(
            {
                "type": "trishool.gateway_request",
                "body_hash": _hash_label(gateway_req_sha256),
                "asserted_by": "gateway",
            }
        )
    events += [
        {"type": "trishool.answer", "answer_sha256": answer_sha256},
        {"type": "trishool.box", "server_id": server_id, "attestation_id": attestation_id},
        {
            "type": "trishool.receipt_v2",
            "receipt_id": v2["receipt_id"],
            "receipt_sha256": receipt_sha256(v2),
        },
    ]
    receipt: dict[str, Any] = {
        "api_version": API_VERSION,
        "receipt_id": v2["receipt_id"],
        "chat_id": chat_id,
        "model": model,
        "workload_keyset_digest": keyset_digest,
        "endpoint": v2["endpoint"],
        "method": v2["method"],
        "served_at": served_at_s,
        "event_log": events,
        "key_id": signing.key_id(signing.public_key_bytes(private_key)),
    }
    receipt["signature"] = private_key.sign(canonical_json(receipt)).hex()
    return receipt


def signature_ok(receipt: dict[str, Any], session_pubkey: bytes) -> bool:
    """ACI section 9.3 check 1 against one key: key id, then Ed25519 over JCS without
    `signature`."""
    try:
        if signing.key_id(session_pubkey) != receipt["key_id"]:
            return False
        unsigned = {key: value for key, value in receipt.items() if key != "signature"}
        Ed25519PublicKey.from_public_bytes(session_pubkey).verify(
            bytes.fromhex(receipt["signature"]), canonical_json(unsigned)
        )
    except (InvalidSignature, ValueError, KeyError, TypeError):
        return False
    return True
