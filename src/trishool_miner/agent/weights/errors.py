from __future__ import annotations


class WeightsError(Exception):
    """Weights pipeline failure. `code` is the machine-readable error code reported upstream.

    Codes: bad_manifest, bad_manifest_sig, key_unwrap_failed, weights_hash_mismatch,
    weights_download_failed, disk_full, chunk_corrupt (internal).
    The message never contains key material.
    """

    def __init__(self, code: str, path: str | None = None) -> None:
        self.code = code
        self.path = path
        super().__init__(f"{code}: {path}" if path else code)
