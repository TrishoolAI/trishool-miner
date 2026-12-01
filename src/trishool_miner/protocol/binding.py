"""The value that ties hardware evidence to one challenge and one session key (spec: Evidence
binding). Both sides compute it; a captured proof cannot be replayed on another session."""

import hashlib

REPORT_DATA_DOMAIN = b"trishool-report-data-v1"
GPU_NONCE_DOMAIN = b"trishool-gpu-nonce-v1"
NO_MODEL = "none"
MAX_NONCE_BYTES = 256


def _field(data: bytes) -> bytes:
    return len(data).to_bytes(4, "big") + data


def report_data(nonce: str, session_key: bytes, model_release_id: str | None) -> bytes:
    """32-byte digest over length-prefixed fields; no model loaded is encoded as 'none'."""
    nonce_bytes = nonce.encode()
    if not nonce_bytes or len(nonce_bytes) > MAX_NONCE_BYTES:
        raise ValueError("nonce must be 1 to 256 bytes")
    if len(session_key) != 32:
        raise ValueError("session_key must be 32 bytes")
    parts = [
        REPORT_DATA_DOMAIN,
        nonce_bytes,
        session_key,
        (NO_MODEL if model_release_id is None else model_release_id).encode(),
    ]
    return hashlib.sha256(b"".join(_field(part) for part in parts)).digest()


def tdx_report_data(digest: bytes) -> bytes:
    """64-byte TDX report_data field: the digest, zero-padded."""
    if len(digest) != 32:
        raise ValueError("report_data must be 32 bytes")
    return digest + bytes(32)


def gpu_nonce(digest: bytes) -> bytes:
    if len(digest) != 32:
        raise ValueError("report_data must be 32 bytes")
    return hashlib.sha256(GPU_NONCE_DOMAIN + digest).digest()


def gpu_nonce_hex(digest: bytes) -> str:
    return gpu_nonce(digest).hex()
