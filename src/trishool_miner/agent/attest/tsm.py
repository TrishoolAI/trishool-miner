"""A TDX quote from configfs-tsm (/sys/kernel/config/tsm/report), for a box in any TDX guest
that is not a dstack CVM. One report entry per quote, removed afterwards; only a `tdx_guest`
provider is accepted, so a quote from another TEE never goes out as a TDX one."""

from __future__ import annotations

import asyncio
import contextlib
import os
import secrets
from typing import Protocol

from trishool_miner.agent.attest.dstack import AttestError

DEFAULT_ROOT = "/sys/kernel/config/tsm/report"
TDX_PROVIDER = "tdx_guest"
# A TDX v4 quote's header and TD report alone are 632 bytes; anything shorter is not a quote.
MIN_QUOTE_BYTES = 632
QUOTE_TIMEOUT_S = 30.0


class ConfigfsOps(Protocol):
    def mkdir(self, path: str) -> None: ...
    def write(self, path: str, data: bytes) -> None: ...
    def read(self, path: str) -> bytes: ...
    def rmdir(self, path: str) -> None: ...


class OsConfigfs:
    def mkdir(self, path: str) -> None:
        os.mkdir(path)

    def write(self, path: str, data: bytes) -> None:
        with open(path, "wb") as handle:
            handle.write(data)

    def read(self, path: str) -> bytes:
        with open(path, "rb") as handle:
            return handle.read()

    def rmdir(self, path: str) -> None:
        os.rmdir(path)


class TsmQuoter:
    def __init__(self, root: str = DEFAULT_ROOT, fs: ConfigfsOps | None = None) -> None:
        self._root = root
        self._fs = fs or OsConfigfs()

    @staticmethod
    def check_report_data(report_data64: bytes) -> None:
        if len(report_data64) != 64:
            raise ValueError("report_data must be 64 bytes")

    async def quote(self, report_data64: bytes) -> bytes:
        """The quote whose report data is `report_data64`. AttestError on any doubt."""
        self.check_report_data(report_data64)
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._quote, report_data64), QUOTE_TIMEOUT_S
            )
        except TimeoutError as error:
            raise AttestError("tsm_unavailable") from error

    def _quote(self, report_data64: bytes) -> bytes:
        entry = os.path.join(self._root, "trishool-" + secrets.token_hex(8))
        try:
            self._fs.mkdir(entry)
        except OSError as error:
            raise AttestError("tsm_unavailable") from error
        try:
            provider = self._fs.read(os.path.join(entry, "provider")).decode().strip()
            if provider != TDX_PROVIDER:
                raise AttestError("tsm_not_tdx")
            self._fs.write(os.path.join(entry, "inblob"), report_data64)
            quote = self._fs.read(os.path.join(entry, "outblob"))
        except (OSError, UnicodeDecodeError) as error:
            raise AttestError("tsm_unavailable") from error
        finally:
            # An entry left behind holds no secret, and goes when the guest restarts.
            with contextlib.suppress(OSError):
                self._fs.rmdir(entry)
        if len(quote) < MIN_QUOTE_BYTES or quote[568:632] != report_data64:
            raise AttestError("tsm_bad_response")
        return quote
