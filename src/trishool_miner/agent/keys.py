"""Boot keys. They live in memory only: never serialized, copied, logged or put in repr."""

from __future__ import annotations

import time
from typing import Any, NoReturn

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey

from trishool_miner.protocol.keyset import DAY_MS, HOUR_MS
from trishool_miner.protocol.signing import key_id, to_text


def _raw_public(key: Ed25519PrivateKey | X25519PrivateKey) -> bytes:  # gitleaks:allow
    return key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


class _E2E:
    """One ML-KEM-768 key and the millisecond when it is replaced."""

    __slots__ = ("not_after", "private", "text")

    def __init__(self, private: MLKEM768PrivateKey, not_after: int) -> None:  # gitleaks:allow
        self.private = private
        self.text = to_text(private.public_key().public_bytes_raw())
        self.not_after = not_after

    def __repr__(self) -> str:
        return "_E2E()"


class _Previous:
    """The end-to-end key a request may still be sealed to, until `until_ms`."""

    __slots__ = ("private", "text", "until_ms")

    def __init__(
        self, private: MLKEM768PrivateKey, text: str, until_ms: int
    ) -> None:  # gitleaks:allow
        self.private = private
        self.text = text
        self.until_ms = until_ms

    def __repr__(self) -> str:
        return "_Previous()"


class BoxKeys:
    """Boot-time key material. Lives in memory only; never serialized, copied or exported."""

    __slots__ = (
        "_e2e",
        "_kex",
        "_kex_pub",
        "_opened",
        "_previous",
        "_receipt",
        "_receipt_text",
        "_session",
        "_session_pub",
    )

    def __init__(
        self,
        session: Ed25519PrivateKey,
        kex: X25519PrivateKey,
        receipt: Ed25519PrivateKey,
        e2e: MLKEM768PrivateKey,
        now_ms: int,
    ) -> None:
        self._session = session
        self._kex = kex
        self._session_pub = _raw_public(session)
        self._kex_pub = _raw_public(kex)
        self._receipt = receipt
        self._receipt_text = to_text(_raw_public(receipt))
        self._e2e = _E2E(e2e, now_ms + DAY_MS)
        self._previous: _Previous | None = None
        self._opened: dict[str, set[bytes]] = {}

    @classmethod
    def generate(cls, now_ms: int | None = None) -> BoxKeys:
        now = time.time_ns() // 1_000_000 if now_ms is None else now_ms
        return cls(
            Ed25519PrivateKey.generate(),
            X25519PrivateKey.generate(),
            Ed25519PrivateKey.generate(),
            MLKEM768PrivateKey.generate(),
            now,
        )

    @property
    def session_pubkey(self) -> bytes:
        return self._session_pub

    @property
    def kex_pubkey(self) -> bytes:
        return self._kex_pub

    @property
    def session_key_id(self) -> str:
        return key_id(self._session_pub)

    @property
    def session_private(self) -> Ed25519PrivateKey:
        """Signing key object for envelope/receipt signing. Must never be serialized."""
        return self._session

    @property
    def e2e_key(self) -> str:
        """Current ML-KEM-768 public key, unpadded base64url."""
        return self._e2e.text

    @property
    def e2e_not_after(self) -> int:
        """Unix milliseconds when the current end-to-end key is replaced."""
        return self._e2e.not_after

    @property
    def receipt_key(self) -> str:
        """Boot Ed25519 public key, unpadded base64url. It signs nothing here."""
        return self._receipt_text

    def rotate_e2e(self, now_ms: int) -> tuple[str, int]:
        """Replace the end-to-end key. The previous private key opens until one hour later.

        Returns the new public key and its `not_after` (now plus 24 hours).
        """
        dropped = None if self._previous is None else self._previous.text
        old = self._e2e
        self._previous = _Previous(old.private, old.text, now_ms + HOUR_MS)
        self._e2e = _E2E(MLKEM768PrivateKey.generate(), now_ms + DAY_MS)
        if dropped is not None:
            self._opened.pop(dropped, None)
        return self._e2e.text, self._e2e.not_after

    def e2e_unwrappers(self, now_ms: int) -> list[tuple[str, MLKEM768PrivateKey]]:
        """Current end-to-end key, then the previous one while its hour lasts."""
        found = [(self._e2e.text, self._e2e.private)]
        prev = self._previous
        if prev is not None and now_ms < prev.until_ms:
            found.append((prev.text, prev.private))
        return found

    def seen_ct(self, key_text: str, digest: bytes) -> bool:
        return digest in self._opened.get(key_text, ())

    def claim_ct(self, key_text: str, digest: bytes) -> bool:
        """Record SHA-256 of an opened capsule for this key. True if it was already recorded."""
        seen = self._opened.setdefault(key_text, set())
        if digest in seen:
            return True
        seen.add(digest)
        return False

    def open_e2e(self, ciphertext: bytes, public_key: str, now_ms: int) -> bytes:
        """Decapsulate with the current key, or the previous key while its hour lasts."""
        if public_key == self._e2e.text:
            return self._e2e.private.decapsulate(ciphertext)
        prev = self._previous
        if prev is not None and public_key == prev.text and now_ms < prev.until_ms:
            return prev.private.decapsulate(ciphertext)
        raise KeyError("e2e_unavailable")

    def sign(self, data: bytes) -> bytes:
        return self._session.sign(data)

    def exchange(self, peer_pub: bytes) -> bytes:
        """X25519 ECDH with the box key-exchange key (used to unwrap weight keys)."""
        return self._kex.exchange(X25519PublicKey.from_public_bytes(peer_pub))

    def __repr__(self) -> str:
        return f"BoxKeys(session_key_id={self.session_key_id!r})"

    def __reduce__(self) -> NoReturn:
        raise TypeError("BoxKeys cannot be serialized")

    def __getstate__(self) -> NoReturn:
        raise TypeError("BoxKeys cannot be serialized")

    def __copy__(self) -> NoReturn:
        raise TypeError("BoxKeys cannot be copied")

    def __deepcopy__(self, memo: Any) -> NoReturn:
        raise TypeError("BoxKeys cannot be copied")
