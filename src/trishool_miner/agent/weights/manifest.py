"""Release manifest signing / verification and structural validation."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from pydantic import ValidationError

from trishool_miner.protocol import signing
from trishool_miner.protocol.errors import ProtocolError
from trishool_miner.protocol.messages import canonical_json
from trishool_miner.protocol.objects import Manifest

from .errors import WeightsError
from .format import num_chunks

SIG_PREFIX = b"trishool-manifest-v1\n"
_HEX64 = re.compile(r"[0-9a-f]{64}")
_RELEASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def manifest_hash(manifest: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(manifest)).hexdigest()


def sign_manifest(manifest: dict[str, Any], control_private_key: Ed25519PrivateKey) -> str:
    return signing.to_text(control_private_key.sign(SIG_PREFIX + canonical_json(manifest)))


def safe_path(path: str) -> bool:
    if not path or path.startswith("/") or "\\" in path or "\0" in path:
        return False
    parts = path.split("/")
    return all(p not in ("", ".", "..") for p in parts)


def valid_release_id(release_id: str) -> bool:
    """A release id is also a folder name on the data disk."""
    return bool(_RELEASE_ID.fullmatch(release_id))


def validate_manifest(manifest: dict[str, Any]) -> Manifest:
    try:
        m = Manifest.model_validate(manifest)
    except ValidationError as exc:
        raise WeightsError("bad_manifest") from exc
    if not valid_release_id(m.model_release_id) or not 0 < m.chunk_size < 2**32:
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
    manifest: dict[str, Any], sig_b64: str, control_pubkey: Ed25519PublicKey
) -> None:
    """Verify the platform signature first, then the structure."""
    try:
        control_pubkey.verify(signing.from_text(sig_b64), SIG_PREFIX + canonical_json(manifest))
    except (InvalidSignature, ProtocolError, ValueError, TypeError) as exc:
        raise WeightsError("bad_manifest_sig") from exc
    validate_manifest(manifest)
