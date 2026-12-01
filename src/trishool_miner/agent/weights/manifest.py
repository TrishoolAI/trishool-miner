"""Release manifest signing / verification and structural validation."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from pydantic import ValidationError

from trishool_miner.protocol.canonical import canonicalize
from trishool_miner.protocol.keys import b64url_decode, b64url_encode, load_public_key
from trishool_miner.protocol.messages import Manifest

from .errors import WeightsError
from .format import num_chunks

SIG_PREFIX = b"trishool-manifest-v1\n"
_HEX64 = re.compile(r"[0-9a-f]{64}")
_RELEASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def manifest_hash(manifest: dict[str, Any]) -> str:
    return hashlib.sha256(canonicalize(manifest)).hexdigest()


def sign_manifest(manifest: dict[str, Any], control_private_key: Ed25519PrivateKey) -> str:
    return b64url_encode(control_private_key.sign(SIG_PREFIX + canonicalize(manifest)))


def safe_path(path: str) -> bool:
    if not path or path.startswith("/") or "\\" in path or "\0" in path:
        return False
    parts = path.split("/")
    return all(p not in ("", ".", "..") for p in parts)


def validate_manifest(manifest: dict[str, Any]) -> Manifest:
    try:
        m = Manifest.model_validate(manifest)
    except ValidationError as exc:
        raise WeightsError("bad_manifest") from exc
    if not _RELEASE_ID.fullmatch(m.model_release_id) or not 0 < m.chunk_size < 2**32:
        raise WeightsError("bad_manifest")
    seen: set[str] = set()
    for f in m.files:
        if (
            not safe_path(f.path)
            or f.path in seen
            or f.size < 0
            or not _HEX64.fullmatch(f.sha256)
            or f.chunks != num_chunks(f.size, m.chunk_size)
        ):
            raise WeightsError("bad_manifest", f.path)
        seen.add(f.path)
    return m


def verify_manifest(
    manifest: dict[str, Any], sig_b64: str, control_pubkey: Ed25519PublicKey | bytes
) -> None:
    """Verify the platform signature first, then the structure."""
    try:
        pub = (
            load_public_key(control_pubkey) if isinstance(control_pubkey, bytes) else control_pubkey
        )
        pub.verify(b64url_decode(sig_b64), SIG_PREFIX + canonicalize(manifest))
    except (InvalidSignature, ValueError, TypeError) as exc:
        raise WeightsError("bad_manifest_sig") from exc
    validate_manifest(manifest)
