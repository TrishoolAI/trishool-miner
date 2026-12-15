from __future__ import annotations

import errno
from collections.abc import Iterator
from contextlib import contextmanager


class WeightsError(Exception):
    """Weights pipeline failure. `code` is the machine-readable error code reported upstream.

    Codes: bad_manifest, bad_manifest_sig, key_unwrap_failed, weights_hash_mismatch,
    weights_download_failed, disk_full, chunk_corrupt (internal). Hugging Face: bad_weights,
    weights_mismatch, private_needs_tee, ticket_unwrap_failed, hf_ticket_timeout,
    hf_exchange_failed, hf_access_denied.
    The message never contains key material, a ticket or a token.
    """

    def __init__(self, code: str, path: str | None = None) -> None:
        self.code = code
        self.path = path
        super().__init__(f"{code}: {path}" if path else code)


@contextmanager
def disk_full_on_enospc() -> Iterator[None]:
    """A disk that fills during a download is `disk_full`, not an unexplained crash."""
    try:
        yield
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise WeightsError("disk_full") from exc
        raise
