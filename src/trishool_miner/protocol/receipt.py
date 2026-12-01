from __future__ import annotations

import hashlib
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from . import binding
from .canonical import canonicalize
from .keys import b64url_decode, b64url_encode, public_key_bytes

VERSION = "trishool-receipt-v1"
SIG_PREFIX = b"trishool-receipt-v1\n"
OUTCOMES = ("completed", "interrupted", "policy_refused")
FINISH_REASONS = ("stop", "length", "tool_calls")
MAX_CLIENT_NONCE_BYTES = 64

_STR_FIELDS = (
    "receipt_id",
    "request_id",
    "server_id",
    "worker_id",
    "attestation_id",
    "session_key_id",
    "box_release_id",
    "model_release_id",
    "weights_manifest_hash",
)
_OPT_STR_FIELDS = ("client_nonce", "patch_id", "toploc_commitment")
_TOP_FIELDS = frozenset(
    {"v", "outcome", "finish_reason", "tokens", "times", "sig", *_STR_FIELDS, *_OPT_STR_FIELDS}
)
_TOKEN_FIELDS = ("input", "cached_input", "output")
_TIME_FIELDS = ("received_at", "first_token_at", "finished_at")


@dataclass(frozen=True)
class AttestationRecord:
    attestation_id: str
    session_pubkey: bytes
    challenge: bytes
    miner_key_id: str
    hotkey: str
    server_id: str | None
    model_release_id: str | None
    report_data: bytes
    verdict: str  # 'pass' when every platform check passed
    admitted_at: int  # unix ms
    revoked_at: int | None = None


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    failed_step: str | None = None


def session_key_id(pubkey_bytes: bytes) -> str:
    return "ed25519:" + hashlib.sha256(pubkey_bytes).hexdigest()[:32]


def _signing_input(receipt: dict[str, Any]) -> bytes:
    return SIG_PREFIX + canonicalize({k: v for k, v in receipt.items() if k != "sig"})


def build_receipt(
    *,
    request_id: str,
    client_nonce: str | None,
    server_id: str,
    worker_id: str,
    attestation_id: str,
    box_release_id: str,
    patch_id: str | None,
    model_release_id: str,
    weights_manifest_hash: str,
    tokens: dict[str, int],
    times: dict[str, int | None],
    outcome: str,
    finish_reason: str | None,
    toploc_commitment: str | None,
    private_key: Ed25519PrivateKey,
    receipt_id: str | None = None,
) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        "v": VERSION,
        "receipt_id": receipt_id or secrets.token_hex(16),
        "request_id": request_id,
        "client_nonce": client_nonce,
        "server_id": server_id,
        "worker_id": worker_id,
        "attestation_id": attestation_id,
        "session_key_id": session_key_id(public_key_bytes(private_key)),
        "box_release_id": box_release_id,
        "patch_id": patch_id,
        "model_release_id": model_release_id,
        "weights_manifest_hash": weights_manifest_hash,
        "tokens": dict(tokens),
        "times": dict(times),
        "outcome": outcome,
        "finish_reason": finish_reason,
        "toploc_commitment": toploc_commitment,
    }
    receipt["sig"] = b64url_encode(private_key.sign(_signing_input(receipt)))
    return receipt


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _format_ok(r: dict[str, Any]) -> bool:
    if r.get("v") != VERSION or set(r) != _TOP_FIELDS:
        return False
    if not all(isinstance(r[k], str) for k in _STR_FIELDS):
        return False
    if not all(r[k] is None or isinstance(r[k], str) for k in _OPT_STR_FIELDS):
        return False
    nonce = r["client_nonce"]
    if nonce is not None and len(nonce.encode()) > MAX_CLIENT_NONCE_BYTES:
        return False
    tokens, times = r["tokens"], r["times"]
    if not isinstance(tokens, dict) or set(tokens) != set(_TOKEN_FIELDS):
        return False
    if not all(_is_int(tokens[k]) for k in _TOKEN_FIELDS):
        return False
    if not isinstance(times, dict) or set(times) != set(_TIME_FIELDS):
        return False
    if not (_is_int(times["received_at"]) and _is_int(times["finished_at"])):
        return False
    if times["first_token_at"] is not None and not _is_int(times["first_token_at"]):
        return False
    outcome, finish = r["outcome"], r["finish_reason"]
    if outcome not in OUTCOMES:
        return False
    if finish is not None and finish not in FINISH_REASONS:
        return False
    if outcome == "completed" and finish is None:
        return False
    if outcome == "policy_refused":
        return True
    return times["first_token_at"] is not None or outcome == "interrupted"


def _attestation_ok(
    r: dict[str, Any],
    pubkey: bytes,
    lookup: Callable[[str], AttestationRecord | None],
) -> bool:
    rec = lookup(r["attestation_id"])
    if rec is None or rec.session_pubkey != pubkey or rec.verdict != "pass":
        return False
    received_at, finished_at = r["times"]["received_at"], r["times"]["finished_at"]
    if rec.admitted_at > received_at:
        return False
    if rec.revoked_at is not None and rec.revoked_at < finished_at:
        return False
    try:
        expected = binding.report_data(
            rec.challenge,
            rec.session_pubkey,
            rec.miner_key_id,
            rec.hotkey,
            rec.server_id,
            rec.model_release_id,
        )
    except ValueError:
        return False
    return expected == rec.report_data


def _sanity_ok(r: dict[str, Any]) -> bool:
    t, tok = r["times"], r["tokens"]
    if any(tok[k] < 0 for k in _TOKEN_FIELDS):
        return False
    if t["received_at"] > t["finished_at"]:
        return False
    ft = t["first_token_at"]
    if ft is not None and not (t["received_at"] <= ft <= t["finished_at"]):
        return False
    return not (r["outcome"] == "policy_refused" and tok["output"] != 0)


def verify_receipt(
    receipt: dict[str, Any],
    session_pubkey: bytes,
    attestation_lookup: Callable[[str], AttestationRecord | None] | None = None,
    release_check: Callable[[dict[str, Any]], bool] | None = None,
) -> VerifyResult:
    """Steps: format, signature, attestation, release, sanity. First failure is reported."""
    if not isinstance(receipt, dict) or not _safe(_format_ok, receipt):
        return VerifyResult(False, "format")
    try:
        sig = b64url_decode(receipt["sig"])
        if session_key_id(session_pubkey) != receipt["session_key_id"]:
            return VerifyResult(False, "signature")
        Ed25519PublicKey.from_public_bytes(session_pubkey).verify(sig, _signing_input(receipt))
    except (ValueError, InvalidSignature, TypeError):
        return VerifyResult(False, "signature")
    if attestation_lookup is not None and not _attestation_ok(
        receipt, session_pubkey, attestation_lookup
    ):
        return VerifyResult(False, "attestation")
    if release_check is not None and not release_check(receipt):
        return VerifyResult(False, "release")
    if not _sanity_ok(receipt):
        return VerifyResult(False, "sanity")
    return VerifyResult(True)


def _safe(fn: Callable[[dict[str, Any]], bool], r: dict[str, Any]) -> bool:
    try:
        return fn(r)
    except (KeyError, TypeError):
        return False
