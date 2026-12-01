from __future__ import annotations

from typing import Any, NoReturn

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey

from trishool_miner.protocol.signing import key_id


def _raw_public(key: Ed25519PrivateKey | X25519PrivateKey) -> bytes:  # gitleaks:allow
    return key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


class BoxKeys:
    """Boot-time key material. Lives in memory only; never serialized, copied or exported."""

    __slots__ = ("_kex", "_kex_pub", "_session", "_session_pub")

    def __init__(self, session: Ed25519PrivateKey, kex: X25519PrivateKey) -> None:
        self._session = session
        self._kex = kex
        self._session_pub = _raw_public(session)
        self._kex_pub = _raw_public(kex)

    @classmethod
    def generate(cls) -> BoxKeys:
        return cls(Ed25519PrivateKey.generate(), X25519PrivateKey.generate())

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
