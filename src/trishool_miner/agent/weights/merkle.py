"""Weights manifest v1 for Hugging Face releases: structural checks and the Merkle root.

Must match the platform byte for byte (shared vectors `weights_manifest_v1`):
leaf = SHA-256(b"trishool-weights-v1\\0" + path + b"\\0" + sha256 bytes); parents are
SHA-256(left || right); an odd node is promoted as-is, never duplicated. Zero files is invalid.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

from trishool_miner.protocol.objects import WeightsFile, WeightsSpec

from .errors import WeightsError
from .manifest import safe_path

LEAF_PREFIX = b"trishool-weights-v1\x00"
_HEX64 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
# Hugging Face repo ids: "org/name", letters, digits, '-', '_', '.'.
_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
HF_SOURCES = frozenset({"hf_public", "hf_private", "hf_gated"})
# Sources whose download needs a token swapped from a platform ticket.
TICKET_SOURCES = frozenset({"hf_private", "hf_gated"})
# A Hugging Face user or organisation name.
_ACCOUNT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
# Never in a manifest (shared vectors `excluded_paths`).
EXCLUDED_PATHS = frozenset({".gitattributes"})


def leaf_hash(path: str, sha256_hex: str) -> bytes:
    return hashlib.sha256(
        LEAF_PREFIX + path.encode() + b"\x00" + bytes.fromhex(sha256_hex)
    ).digest()


def merkle_root(files: Sequence[tuple[str, str]]) -> str:
    """Root over (path, sha256 hex) pairs, already sorted by path."""
    if not files:
        raise WeightsError("bad_weights")
    level = [leaf_hash(path, digest) for path, digest in files]
    while len(level) > 1:
        parents = [
            hashlib.sha256(level[i] + level[i + 1]).digest() for i in range(0, len(level) - 1, 2)
        ]
        if len(level) % 2:
            parents.append(level[-1])
        level = parents
    return level[0].hex()


def manifest_root(files: Sequence[WeightsFile]) -> str:
    return merkle_root([(f.path, f.sha256) for f in files])


def validate_weights(spec: WeightsSpec) -> None:
    """Refuse a `weights` block that is malformed or whose manifest does not give its root."""
    if (
        spec.source not in HF_SOURCES
        or not _REPO.fullmatch(spec.repo)
        or not _COMMIT.fullmatch(spec.commit)
        or not _HEX64.fullmatch(spec.merkle_root)
        or not spec.manifest
        or (spec.source == "hf_gated") != (spec.resource is not None)
        or (spec.resource is not None and not _ACCOUNT.fullmatch(spec.resource))
    ):
        raise WeightsError("bad_weights")
    paths = [f.path for f in spec.manifest]
    if paths != sorted(paths, key=str.encode) or len(set(paths)) != len(paths):
        raise WeightsError("bad_weights")
    for f in spec.manifest:
        if (
            not safe_path(f.path)
            or f.path in EXCLUDED_PATHS
            or f.size < 0
            or not _HEX64.fullmatch(f.sha256)
        ):
            raise WeightsError("bad_weights", f.path)
    if manifest_root(spec.manifest) != spec.merkle_root:
        raise WeightsError("bad_weights", "merkle_root")
