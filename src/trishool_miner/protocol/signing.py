"""Ed25519 keys and message signatures. Public keys and signatures travel as unpadded
URL-safe base64, decoded strictly (no padding, no other alphabet). Private keys never leave
the process that made them."""

import base64
import hashlib
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

from trishool_miner.protocol.errors import ProtocolError
from trishool_miner.protocol.messages import canonical

_ALPHABET = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")


def new_private_key() -> Ed25519PrivateKey:
    return Ed25519PrivateKey.generate()


def private_key_bytes(key: Ed25519PrivateKey) -> bytes:
    return key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())


def private_key_from_bytes(raw: bytes) -> Ed25519PrivateKey:
    return Ed25519PrivateKey.from_private_bytes(raw)


def public_key_bytes(key: Ed25519PrivateKey | Ed25519PublicKey) -> bytes:  # gitleaks:allow
    if isinstance(key, Ed25519PrivateKey):
        key = key.public_key()
    return key.public_bytes(Encoding.Raw, PublicFormat.Raw)


def public_key_text(key: Ed25519PrivateKey | Ed25519PublicKey) -> str:  # gitleaks:allow
    return to_text(public_key_bytes(key))


def key_id(public_key: bytes) -> str:
    """Fingerprint of a public key: 'ed25519:' plus the first 32 hex characters of its SHA-256."""
    return "ed25519:" + hashlib.sha256(public_key).hexdigest()[:32]


def sign_bytes(key: Ed25519PrivateKey, data: bytes) -> str:
    return to_text(key.sign(data))


def sign(key: Ed25519PrivateKey, message: dict[str, Any]) -> dict[str, Any]:
    """The message with its `sig` set."""
    return message | {"sig": sign_bytes(key, canonical(message))}


def verify(public_key: str, message: dict[str, Any]) -> None:
    verify_bytes(public_key, canonical(message), message.get("sig"))


def verify_bytes(public_key: str, data: bytes, signature: Any) -> None:
    key = load_public_key(public_key)
    if not isinstance(signature, str):
        raise ProtocolError("bad_signature")
    try:
        key.verify(from_text(signature), data)
    except (InvalidSignature, ProtocolError):
        raise ProtocolError("bad_signature") from None


def load_public_key(text: str) -> Ed25519PublicKey:
    try:
        return Ed25519PublicKey.from_public_bytes(from_text(text))
    except (ValueError, ProtocolError):
        raise ProtocolError("bad_key") from None


def to_text(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def from_text(text: str) -> bytes:
    if not isinstance(text, str) or not _ALPHABET.issuperset(text):
        raise ProtocolError("bad_encoding")
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except ValueError:
        raise ProtocolError("bad_encoding") from None
