"""The value that ties hardware evidence to one challenge and one session key (spec: Evidence
binding). Both sides compute it; a captured proof cannot be replayed on another session."""

import hashlib

REPORT_DATA_DOMAIN = b"trishool-report-data-v1"
GPU_NONCE_DOMAIN = b"trishool-gpu-nonce-v1"
GPU_BINDING_DOMAIN = b"trishool-gpu-binding-v1"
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


def tdx_report_data(digest: bytes, gpu: bytes | None = None) -> bytes:
    """64-byte TDX report_data field: the digest, then the GPU binding (zeros without one)."""
    if len(digest) != 32:
        raise ValueError("report_data must be 32 bytes")
    if gpu is not None and len(gpu) != 32:
        raise ValueError("gpu binding must be 32 bytes")
    return digest + (gpu or bytes(32))


def gpu_binding(evidence_sha256: bytes) -> bytes:
    """32 bytes that tie the box's current GPU evidence (a hub-asked AttestGpu body, by its
    SHA-256) to a quote: the upper half of report_data (spec: GPU proof, refresh)."""
    if len(evidence_sha256) != 32:
        raise ValueError("evidence_sha256 must be 32 bytes")
    return hashlib.sha256(_field(GPU_BINDING_DOMAIN) + _field(evidence_sha256)).digest()


def gpu_nonce(digest: bytes) -> bytes:
    if len(digest) != 32:
        raise ValueError("report_data must be 32 bytes")
    return hashlib.sha256(GPU_NONCE_DOMAIN + digest).digest()


def gpu_nonce_hex(digest: bytes) -> str:
    return gpu_nonce(digest).hex()
