from __future__ import annotations

import hashlib

REPORT_DATA_DOMAIN = b"trishool-report-data-v1"
GPU_NONCE_DOMAIN = b"trishool-gpu-nonce-v1"
NONE = "none"


def _field(data: bytes) -> bytes:
    return len(data).to_bytes(4, "big") + data


def report_data(
    challenge: bytes,
    session_pubkey: bytes,
    miner_key_id: str,
    hotkey: str,
    server_id: str | None,
    model_release_id: str | None,
) -> bytes:
    """32-byte digest over length-prefixed fields; unknown server/model are encoded as 'none'."""
    if len(challenge) != 32:
        raise ValueError("challenge must be 32 bytes")
    if len(session_pubkey) != 32:
        raise ValueError("session_pubkey must be 32 bytes")
    parts = [
        REPORT_DATA_DOMAIN,
        challenge,
        session_pubkey,
        miner_key_id.encode(),
        hotkey.encode(),
        (NONE if server_id is None else server_id).encode(),
        (NONE if model_release_id is None else model_release_id).encode(),
    ]
    return hashlib.sha256(b"".join(_field(p) for p in parts)).digest()


def tdx_report_data(rd32: bytes) -> bytes:
    """64-byte TDX report_data field: digest zero-padded."""
    if len(rd32) != 32:
        raise ValueError("report_data must be 32 bytes")
    return rd32 + bytes(32)


def gpu_nonce(rd32: bytes) -> bytes:
    if len(rd32) != 32:
        raise ValueError("report_data must be 32 bytes")
    return hashlib.sha256(GPU_NONCE_DOMAIN + rd32).digest()


def gpu_nonce_hex(rd32: bytes) -> str:
    return gpu_nonce(rd32).hex()
