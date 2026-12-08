"""Release data-key wrapping to the box's X25519 key.

wrap_key_k = HKDF-SHA256(X25519(eph, box_pub), salt=eph_pub||box_pub,
info=b'trishool-weights-key-v1|' + release_id); AES-256-GCM(random 12-byte nonce,
aad=release_id) of the 32-byte data key.

A private Hugging Face release's OIDC ticket (`hf_ticket`) uses the same wrap with
info=b'trishool-hf-ticket-v1|' + release_id, so a wrapped key and a wrapped ticket never
open as each other. The signed ciphertext links (`weights_key.urls`, `weights_urls`) use
info=b'trishool-weights-urls-v1|' + release_id; their plaintext is the canonical JSON
{path: url}.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from typing import Any

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from trishool_miner.protocol import signing

from .errors import WeightsError

KEY_INFO = b"trishool-weights-key-v1|"
TICKET_INFO = b"trishool-hf-ticket-v1|"
URLS_INFO = b"trishool-weights-urls-v1|"


def _kek(shared: bytes, epk: bytes, box_pub: bytes, release_id: str, info: bytes) -> bytes:
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=epk + box_pub,
        info=info + release_id.encode(),
    ).derive(shared)


def _wrap(secret: bytes, box_kex_pub: bytes, release_id: str, info: bytes) -> dict[str, Any]:
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey

    eph = X25519PrivateKey.generate()
    epk = eph.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    shared = eph.exchange(X25519PublicKey.from_public_bytes(box_kex_pub))
    nonce = os.urandom(12)
    ct = AESGCM(_kek(shared, epk, box_kex_pub, release_id, info)).encrypt(
        nonce, secret, release_id.encode()
    )
    return {"epk": signing.to_text(epk), "nonce": signing.to_text(nonce), "ct": signing.to_text(ct)}


def _unwrap(
    wrapped: Mapping[str, Any],
    exchange: Callable[[bytes], bytes],
    kex_pubkey: bytes,
    release_id: str,
    info: bytes,
) -> bytes:
    epk = signing.from_text(wrapped["epk"])
    nonce = signing.from_text(wrapped["nonce"])
    ct = signing.from_text(wrapped["ct"])
    return AESGCM(_kek(exchange(epk), epk, kex_pubkey, release_id, info)).decrypt(
        nonce, ct, release_id.encode()
    )


def wrap_key(data_key: bytes, box_kex_pub: bytes, release_id: str) -> dict[str, Any]:
    """Platform/test side. Returns the `epk`, `nonce` and `ct` of a `weights_key` body."""
    return _wrap(data_key, box_kex_pub, release_id, KEY_INFO)


def unwrap_key(
    wrapped: Mapping[str, Any],
    exchange: Callable[[bytes], bytes],
    kex_pubkey: bytes,
    release_id: str,
) -> bytes:
    """Box side. `exchange(peer_pub) -> shared` does X25519 with the box's private key."""
    try:
        key = _unwrap(wrapped, exchange, kex_pubkey, release_id, KEY_INFO)
    except Exception as exc:
        raise WeightsError("key_unwrap_failed") from exc
    if len(key) != 32:
        raise WeightsError("key_unwrap_failed")
    return key


def wrap_ticket(ticket: str, box_kex_pub: bytes, release_id: str) -> dict[str, Any]:
    """Platform/test side. The `ticket` object of an `hf_ticket` body."""
    return _wrap(ticket.encode(), box_kex_pub, release_id, TICKET_INFO)


def unwrap_ticket(
    wrapped: Mapping[str, Any],
    exchange: Callable[[bytes], bytes],
    kex_pubkey: bytes,
    release_id: str,
) -> str:
    """Box side: the OIDC ticket (a JWT). Held in memory only, never logged."""
    try:
        return _unwrap(wrapped, exchange, kex_pubkey, release_id, TICKET_INFO).decode("ascii")
    except Exception as exc:
        raise WeightsError("ticket_unwrap_failed") from exc


def wrap_urls(urls: dict[str, str], box_kex_pub: bytes, release_id: str) -> dict[str, Any]:
    """Platform/test side. The `urls` object of a `weights_key` or `weights_urls` body."""
    plain = json.dumps(urls, sort_keys=True, separators=(",", ":")).encode()
    return _wrap(plain, box_kex_pub, release_id, URLS_INFO)


def unwrap_urls(
    wrapped: Mapping[str, Any],
    exchange: Callable[[bytes], bytes],
    kex_pubkey: bytes,
    release_id: str,
) -> dict[str, str]:
    """Box side: {path: signed url}. Held in memory only, never logged."""
    try:
        urls = json.loads(_unwrap(wrapped, exchange, kex_pubkey, release_id, URLS_INFO))
    except Exception as exc:
        raise WeightsError("urls_unwrap_failed") from exc
    if not isinstance(urls, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and v.startswith("https://")
        for k, v in urls.items()
    ):
        raise WeightsError("urls_unwrap_failed")
    return urls
