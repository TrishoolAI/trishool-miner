"""AES-256-GCM line frames after `admitted`. Spec: docs/box_protocol_v1.md.

One layout. The 12-byte header is the AES-GCM nonce and is not repeated. Keys exist only
as zeroable buffers and never appear in ``repr``.
"""

from __future__ import annotations

import zlib
from typing import Any, NoReturn

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from trishool_miner.protocol.messages import MAX_FRAME_BYTES

HEADER_LEN = 12
TAG_LEN = 16
VERSION = 1
FLAG_COMPRESSED = 0x01
INFO_HUB_TO_BOX = b"trishool-line-v1 hub-to-box"
INFO_BOX_TO_HUB = b"trishool-line-v1 box-to-hub"


class LineCryptoError(Exception):
    """A frame or key-agreement failure that closes the line. `code` is safe to log."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class LineKeys:
    """The two direction keys. Memory only: ``repr`` hides them and ``forget`` zeroes them."""

    __slots__ = ("_box_to_hub", "_hub_to_box")

    def __init__(self, hub_to_box: bytes, box_to_hub: bytes) -> None:
        if len(hub_to_box) != 32 or len(box_to_hub) != 32:
            raise LineCryptoError("bad_kex")
        self._hub_to_box = bytearray(hub_to_box)
        self._box_to_hub = bytearray(box_to_hub)

    def hub_to_box(self) -> bytes:
        return bytes(self._hub_to_box)

    def box_to_hub(self) -> bytes:
        return bytes(self._box_to_hub)

    def forget(self) -> None:
        self._hub_to_box[:] = b"\x00" * len(self._hub_to_box)
        self._box_to_hub[:] = b"\x00" * len(self._box_to_hub)

    def __repr__(self) -> str:
        return "LineKeys()"

    def __str__(self) -> str:
        return "LineKeys()"

    def __reduce__(self) -> NoReturn:
        raise TypeError("LineKeys cannot be serialized")

    def __getstate__(self) -> NoReturn:
        raise TypeError("LineKeys cannot be serialized")

    def __copy__(self) -> NoReturn:
        raise TypeError("LineKeys cannot be copied")

    def __deepcopy__(self, memo: Any) -> NoReturn:
        raise TypeError("LineKeys cannot be copied")


def _hkdf(shared: bytes, salt: bytes, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=info).derive(shared)


def derive_line_keys(shared: bytes, line_kex: bytes, box_kex_pub: bytes) -> LineKeys:
    """HKDF-SHA256 of the X25519 shared secret. A 32-byte run of zeros is refused.

    Salt is the raw hub public key (``line_kex``) followed by the raw box public key.
    """
    if len(shared) != 32 or len(line_kex) != 32 or len(box_kex_pub) != 32:
        raise LineCryptoError("bad_kex")
    if shared == b"\x00" * 32:
        raise LineCryptoError("bad_kex")
    salt = line_kex + box_kex_pub
    return LineKeys(
        _hkdf(shared, salt, INFO_HUB_TO_BOX),
        _hkdf(shared, salt, INFO_BOX_TO_HUB),
    )


def hub_line_keys(box_kex_pub: bytes) -> tuple[bytes, LineKeys]:
    """Hub side of the same agreement. Returns ``(raw line_kex, keys)``."""
    hub = X25519PrivateKey.generate()
    line_kex = hub.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    shared = hub.exchange(X25519PublicKey.from_public_bytes(box_kex_pub))
    return line_kex, derive_line_keys(shared, line_kex, box_kex_pub)


def header(flags: int, number: int) -> bytes:
    """12-byte header. This is the AES-GCM nonce."""
    if flags & ~FLAG_COMPRESSED or not 0 <= number < 2**64:
        raise LineCryptoError("bad_header")
    return bytes((VERSION, flags, 0, 0)) + number.to_bytes(8, "big")


def deflate_raw(plaintext: bytes) -> bytes:
    comp = zlib.compressobj(wbits=-15)
    return comp.compress(plaintext) + comp.flush()


def inflate_raw(data: bytes) -> bytes:
    """Raw deflate. Output past 64 MiB closes the line."""
    dec = zlib.decompressobj(wbits=-15)
    try:
        out = dec.decompress(data, MAX_FRAME_BYTES + 1)
        if dec.unconsumed_tail or len(out) > MAX_FRAME_BYTES:
            raise LineCryptoError("frame_too_large")
        out += dec.flush()
    except zlib.error:
        raise LineCryptoError("bad_frame") from None
    if len(out) > MAX_FRAME_BYTES:
        raise LineCryptoError("frame_too_large")
    if not dec.eof:
        raise LineCryptoError("bad_frame")
    return out


def seal(key: bytes, number: int, plaintext: bytes, *, compress: bool) -> bytes:
    """Header (the nonce) followed by ciphertext and the 16-byte tag. Nonce is not repeated."""
    flags = FLAG_COMPRESSED if compress else 0
    nonce = header(flags, number)
    body = deflate_raw(plaintext) if compress else plaintext
    return nonce + AESGCM(key).encrypt(nonce, body, None)


def open_payload(key: bytes, expected: int, frame: bytes) -> tuple[int, bytes]:
    """Check the header and message number, then decrypt. Does not inflate.

    `expected` is the only acceptable message number (the previous one plus 1, starting at 1).
    """
    if len(frame) < HEADER_LEN + TAG_LEN:
        raise LineCryptoError("truncated")
    if frame[0] != VERSION or frame[2] != 0 or frame[3] != 0 or frame[1] & ~FLAG_COMPRESSED:
        raise LineCryptoError("bad_header")
    number = int.from_bytes(frame[4:12], "big")
    if number != expected:
        raise LineCryptoError("replay" if number < expected else "skipped")
    try:
        payload = AESGCM(key).decrypt(bytes(frame[:HEADER_LEN]), bytes(frame[HEADER_LEN:]), None)
    except (InvalidTag, ValueError):
        raise LineCryptoError("bad_tag") from None
    return frame[1], payload
