"""Where the wenc loader fetches each file's ciphertext: the public base URL (old platforms) or
short-lived signed links the platform wraps to the box (renewed on refusal or near expiry).
A signed link is a credential: it is never logged and never put in an error."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Protocol

from .errors import WeightsError

# Links last 60 minutes; a set this close to its end (45 minutes old) is replaced before the
# next request.
LINKS_MARGIN_MS = 15 * 60_000
# Fresh link sets in a row that storage refused before the load gives up.
MAX_LINK_RENEWALS = 3

Renew = Callable[[], Awaitable[tuple[dict[str, str], int]]]


class Links(Protocol):
    async def url(self, path: str) -> str: ...
    async def refused(self, path: str, used: str) -> None: ...
    async def renew_now(self) -> None: ...
    def succeeded(self) -> None: ...


class BaseUrlLinks:
    """`{ciphertext_base_url}/{path}.wenc`, public. A refusal is final."""

    def __init__(self, base_url: str) -> None:
        self._base = base_url.rstrip("/")

    async def url(self, path: str) -> str:
        return f"{self._base}/{path}.wenc"

    async def refused(self, path: str, used: str) -> None:
        raise WeightsError("weights_download_failed", path)

    async def renew_now(self) -> None:
        return None

    def succeeded(self) -> None:
        return None


class SignedLinks:
    """One signed link per file, from `weights_key.urls`; `renew()` asks the platform for a new
    set (`weights_urls_request`) and returns it with its expiry (unix ms)."""

    def __init__(
        self,
        urls: dict[str, str],
        expires_at_ms: int,
        renew: Renew,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._urls = urls
        self._expires_at_ms = expires_at_ms
        self._renew = renew
        self._clock_ms = clock_ms or (lambda: time.time_ns() // 1_000_000)
        self._lock = asyncio.Lock()
        self.renewals = 0

    async def url(self, path: str) -> str:
        async with self._lock:
            if self._expires_at_ms - self._clock_ms() < LINKS_MARGIN_MS:
                await self._fetch()
            link = self._urls.get(path)
        if link is None:
            raise WeightsError("weights_download_failed", path)
        return link

    async def refused(self, path: str, used: str) -> None:
        async with self._lock:
            if self._urls.get(path) != used:
                return  # another file already renewed the set
            self.renewals += 1
            if self.renewals > MAX_LINK_RENEWALS:
                raise WeightsError("weights_links_refused", path)
            await self._fetch()

    async def renew_now(self) -> None:
        """A stalled download: start again from a new grant."""
        async with self._lock:
            await self._fetch()

    def succeeded(self) -> None:
        self.renewals = 0

    async def _fetch(self) -> None:
        self._urls, self._expires_at_ms = await self._renew()
