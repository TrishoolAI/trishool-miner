"""wenc v1: chunked, resumable AES-256-GCM file encryption. See FORMAT.md for the full spec.

Header (64 bytes): magic b'TWENC1\\0\\0' | version u32=1 | chunk_size u32 | plaintext_size u64 |
file_salt[16] | zero padding. Then one wire chunk per plaintext chunk (ct || 16-byte tag),
chunk i at offset 64 + i*(chunk_size+16). Per-file key = HKDF-SHA256(data_key, salt=file_salt,
info=b'trishool-wenc-v1|' + release_id + b'|' + path). Nonce = 8 zero bytes || index u32 BE.
AAD = b'trishool-wenc-v1' | lp(release_id) | lp(path) | index u32 | is_last u8 (lp = u32 BE length).
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .errors import WeightsError

MAGIC = b"TWENC1\0\0"
VERSION = 1
HEADER_SIZE = 64
TAG_SIZE = 16
DEFAULT_CHUNK_SIZE = 64 * 1024 * 1024
_HEADER_STRUCT = struct.Struct(">8sIIQ16s")
_LABEL = b"trishool-wenc-v1"
_READ_BUF = 4 * 1024 * 1024


@dataclass(frozen=True)
class Header:
    chunk_size: int
    plaintext_size: int
    file_salt: bytes

    @property
    def num_chunks(self) -> int:
        return num_chunks(self.plaintext_size, self.chunk_size)


def num_chunks(plaintext_size: int, chunk_size: int) -> int:
    """Number of chunks; an empty file has one empty chunk."""
    return max(1, -(-plaintext_size // chunk_size))


def pack_header(chunk_size: int, plaintext_size: int, file_salt: bytes) -> bytes:
    if len(file_salt) != 16:
        raise ValueError("file_salt must be 16 bytes")
    raw = _HEADER_STRUCT.pack(MAGIC, VERSION, chunk_size, plaintext_size, file_salt)
    return raw + b"\0" * (HEADER_SIZE - len(raw))


def unpack_header(raw: bytes) -> Header:
    if len(raw) != HEADER_SIZE:
        raise WeightsError("chunk_corrupt")
    magic, version, chunk_size, size, salt = _HEADER_STRUCT.unpack(raw[: _HEADER_STRUCT.size])
    if magic != MAGIC or version != VERSION or chunk_size == 0 or any(raw[_HEADER_STRUCT.size :]):
        raise WeightsError("chunk_corrupt")
    return Header(chunk_size, size, salt)


def derive_file_key(data_key: bytes, file_salt: bytes, release_id: str, path: str) -> bytes:
    info = _LABEL + b"|" + release_id.encode() + b"|" + path.encode()
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=file_salt, info=info).derive(data_key)


def chunk_nonce(index: int) -> bytes:
    return b"\0" * 8 + struct.pack(">I", index)


def _lp(b: bytes) -> bytes:
    return struct.pack(">I", len(b)) + b


def chunk_aad(release_id: str, path: str, index: int, is_last: bool) -> bytes:
    return (
        _LABEL
        + _lp(release_id.encode())
        + _lp(path.encode())
        + struct.pack(">IB", index, 1 if is_last else 0)
    )


def chunk_offset(index: int, chunk_size: int) -> int:
    return HEADER_SIZE + index * (chunk_size + TAG_SIZE)


def chunk_wire_len(header: Header, index: int) -> int:
    """Number of ciphertext bytes (including tag) for chunk `index`."""
    if index == header.num_chunks - 1:
        plain = header.plaintext_size - index * header.chunk_size
    else:
        plain = header.chunk_size
    return plain + TAG_SIZE


def encrypted_size(header: Header) -> int:
    return chunk_offset(header.num_chunks - 1, header.chunk_size) + chunk_wire_len(
        header, header.num_chunks - 1
    )


def encrypt_chunk(
    file_key: bytes, release_id: str, path: str, index: int, is_last: bool, plain: bytes
) -> bytes:
    return AESGCM(file_key).encrypt(
        chunk_nonce(index), plain, chunk_aad(release_id, path, index, is_last)
    )


def decrypt_chunk(
    file_key: bytes, release_id: str, path: str, index: int, is_last: bool, blob: bytes
) -> bytes:
    """Decrypt one wire chunk; raises WeightsError('chunk_corrupt') on authentication failure."""
    try:
        return AESGCM(file_key).decrypt(
            chunk_nonce(index), blob, chunk_aad(release_id, path, index, is_last)
        )
    except InvalidTag as exc:
        raise WeightsError("chunk_corrupt", path) from exc


def encrypt_file(
    src_path: Path,
    dst_path: Path,
    data_key: bytes,
    release_id: str,
    rel_path: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    """Streaming publish-side encryption. Returns a ManifestFile dict."""
    import hashlib

    src_path, dst_path = Path(src_path), Path(dst_path)
    size = src_path.stat().st_size
    n = num_chunks(size, chunk_size)
    salt = os.urandom(16)
    key = derive_file_key(data_key, salt, release_id, rel_path)
    sha = hashlib.sha256()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with src_path.open("rb") as src, dst_path.open("wb") as dst:
        dst.write(pack_header(chunk_size, size, salt))
        for i in range(n):
            plain = src.read(chunk_size)
            sha.update(plain)
            dst.write(encrypt_chunk(key, release_id, rel_path, i, i == n - 1, plain))
    return {"path": rel_path, "size": size, "sha256": sha.hexdigest(), "chunks": n}
