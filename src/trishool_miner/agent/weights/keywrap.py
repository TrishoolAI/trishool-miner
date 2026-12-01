"""Release data-key wrapping to the box's X25519 key.

wrap_key_k = HKDF-SHA256(X25519(eph, box_pub), salt=eph_pub||box_pub,
info=b'trishool-weights-key-v1|' + release_id); AES-256-GCM(random 12-byte nonce,
aad=release_id) of the 32-byte data key.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from trishool_miner.protocol.keys import b64url_decode, b64url_encode
from trishool_miner.protocol.messages import WrappedKey

from .errors import WeightsError


def _kek(shared: bytes, epk: bytes, box_pub: bytes, release_id: str) -> bytes:
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=epk + box_pub,
        info=b"trishool-weights-key-v1|" + release_id.encode(),
    ).derive(shared)


def wrap_key(data_key: bytes, box_kex_pub: bytes, release_id: str) -> dict[str, Any]:
    """Platform/test side. Returns WrappedKey fields (b64url)."""
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey

    eph = X25519PrivateKey.generate()
    epk = eph.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    shared = eph.exchange(X25519PublicKey.from_public_bytes(box_kex_pub))
    nonce = os.urandom(12)
    ct = AESGCM(_kek(shared, epk, box_kex_pub, release_id)).encrypt(
        nonce, data_key, release_id.encode()
    )
    return {"epk": b64url_encode(epk), "nonce": b64url_encode(nonce), "ct": b64url_encode(ct)}


def unwrap_key(
    wrapped: dict[str, Any] | WrappedKey,
    exchange: Callable[[bytes], bytes],
    kex_pubkey: bytes,
    release_id: str,
) -> bytes:
    """Box side. `exchange(peer_pub) -> shared` does X25519 with the box's private key."""
    try:
        w = wrapped if isinstance(wrapped, WrappedKey) else WrappedKey.model_validate(wrapped)
        epk, nonce, ct = b64url_decode(w.epk), b64url_decode(w.nonce), b64url_decode(w.ct)
        key = AESGCM(_kek(exchange(epk), epk, kex_pubkey, release_id)).decrypt(
            nonce, ct, release_id.encode()
        )
    except Exception as exc:
        raise WeightsError("key_unwrap_failed") from exc
    if len(key) != 32:
        raise WeightsError("key_unwrap_failed")
    return key
