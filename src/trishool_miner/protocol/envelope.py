from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .canonical import canonicalize
from .keys import b64url_decode, b64url_encode

VERSION = "trishool-line-v1"
SIG_PREFIX = b"trishool-line-v1\n"

MALFORMED = "malformed"
BAD_VERSION = "bad_version"
UNSIGNED = "unsigned"
BAD_SIGNATURE = "bad_signature"
TYPE_NOT_ALLOWED = "type_not_allowed"
STALE_SEQ = "stale_seq"
WRONG_CONN = "wrong_conn"


class EnvelopeRejectedError(Exception):
    """Raised when an incoming line message is dropped; `reason` is a short code."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Envelope:
    type: str
    seq: int
    ts: int
    body: dict[str, Any]


class SeqCounter:
    """Monotonic sequence numbers starting at 1."""

    def __init__(self) -> None:
        self._last = 0

    def next(self) -> int:
        self._last += 1
        return self._last


def _now_ms() -> int:
    return int(time.time() * 1000)


def _signing_input(unsigned: dict[str, Any]) -> bytes:
    return SIG_PREFIX + canonicalize(unsigned)


def sign_envelope(
    type: str,
    seq: int,
    body: dict[str, Any],
    private_key: Ed25519PrivateKey,
    ts: int | None = None,
    conn: str | None = None,
) -> dict[str, Any]:
    env: dict[str, Any] = {
        "v": VERSION,
        "type": type,
        "seq": seq,
        "ts": _now_ms() if ts is None else ts,
        "body": body,
    }
    if conn is not None:
        env["conn"] = conn
    env["sig"] = b64url_encode(private_key.sign(_signing_input(env)))
    return env


class EnvelopeVerifier:
    def __init__(
        self,
        public_key: Ed25519PublicKey,
        allowed_types: set[str] | frozenset[str],
        max_skew_ms: int | None = None,
        expected_conn: str | None = None,
    ) -> None:
        self._key = public_key
        self._allowed = frozenset(allowed_types)
        self._max_skew_ms = max_skew_ms
        self._expected_conn = expected_conn
        self.last_seq = 0

    def verify(self, raw: str | bytes | dict[str, Any]) -> Envelope:
        if isinstance(raw, dict):
            obj: Any = raw
        else:
            try:
                obj = json.loads(raw)
            except (ValueError, UnicodeDecodeError) as exc:
                raise EnvelopeRejectedError(MALFORMED) from exc
        if not isinstance(obj, dict):
            raise EnvelopeRejectedError(MALFORMED)
        if obj.get("v") != VERSION:
            raise EnvelopeRejectedError(BAD_VERSION)
        sig = obj.get("sig")
        if sig is None:
            raise EnvelopeRejectedError(UNSIGNED)
        if not isinstance(sig, str):
            raise EnvelopeRejectedError(MALFORMED)
        typ, seq, ts, body = obj.get("type"), obj.get("seq"), obj.get("ts"), obj.get("body")
        if not isinstance(typ, str) or not isinstance(body, dict):
            raise EnvelopeRejectedError(MALFORMED)
        if not isinstance(seq, int) or isinstance(seq, bool) or seq < 0:
            raise EnvelopeRejectedError(MALFORMED)
        if not isinstance(ts, int) or isinstance(ts, bool):
            raise EnvelopeRejectedError(MALFORMED)
        try:
            sig_bytes = b64url_decode(sig)
            self._key.verify(
                sig_bytes, _signing_input({k: v for k, v in obj.items() if k != "sig"})
            )
        except (ValueError, InvalidSignature, TypeError) as exc:
            raise EnvelopeRejectedError(BAD_SIGNATURE) from exc
        if self._expected_conn is not None and obj.get("conn") != self._expected_conn:
            raise EnvelopeRejectedError(WRONG_CONN)
        if typ not in self._allowed:
            raise EnvelopeRejectedError(TYPE_NOT_ALLOWED)
        if self._max_skew_ms is not None and abs(_now_ms() - ts) > self._max_skew_ms:
            raise EnvelopeRejectedError(STALE_SEQ)
        if seq <= self.last_seq:
            raise EnvelopeRejectedError(STALE_SEQ)
        self.last_seq = seq
        return Envelope(type=typ, seq=seq, ts=ts, body=body)
