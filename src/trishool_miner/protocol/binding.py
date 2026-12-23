"""The value that ties hardware evidence to one challenge and one session key (spec: Evidence
binding). Both sides compute it; a captured proof cannot be replayed on another session.
Binding 2 (a box that declares `binding: 2`) also binds the engine its launcher runs, so the
quote names the engine after an update; binding 1 is unchanged."""

import hashlib
import re
from dataclasses import dataclass

REPORT_DATA_DOMAIN = b"trishool-report-data-v1"
REPORT_DATA_DOMAIN_V2 = b"trishool-report-data-v2"
GPU_NONCE_DOMAIN = b"trishool-gpu-nonce-v1"
NO_MODEL = "none"
MAX_NONCE_BYTES = 256
ENGINE_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}\Z")


@dataclass(frozen=True)
class Engine:
    """The engine container the launcher runs: its release ("compose" for the compose's own
    engine) and image digest."""

    release_id: str
    digest: str


def _field(data: bytes) -> bytes:
    return len(data).to_bytes(4, "big") + data


def report_data(
    nonce: str, session_key: bytes, model_release_id: str | None, engine: Engine | None = None
) -> bytes:
    """32-byte digest over length-prefixed fields; no model loaded is encoded as 'none'. With
    `engine` it is binding 2: its own domain and the engine's release and digest after them."""
    nonce_bytes = nonce.encode()
    if not nonce_bytes or len(nonce_bytes) > MAX_NONCE_BYTES:
        raise ValueError("nonce must be 1 to 256 bytes")
    if len(session_key) != 32:
        raise ValueError("session_key must be 32 bytes")
    parts = [
        REPORT_DATA_DOMAIN if engine is None else REPORT_DATA_DOMAIN_V2,
        nonce_bytes,
        session_key,
        (NO_MODEL if model_release_id is None else model_release_id).encode(),
    ]
    if engine is not None:
        if not engine.release_id or ENGINE_DIGEST.fullmatch(engine.digest) is None:
            raise ValueError("engine must have a release and a sha256:<64 hex> digest")
        parts += [engine.release_id.encode(), engine.digest.encode()]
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
