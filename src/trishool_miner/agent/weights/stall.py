"""The stall rule for weight downloads: no bytes for 5 minutes is a stall. The first stall gets
one more try with a new grant (token or links); the second, 10 minutes without a byte, fails the
load `weights_download_stalled` (a cut network must not retry forever). Network errors in between
are retried as usual; the bytes already downloaded stay, so the next load resumes."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

from .errors import WeightsError

STALL_S = 5 * 60.0


class StallWatch:
    def __init__(self, clock: Callable[[], float] = time.monotonic, stall_s: float = STALL_S):
        self._clock = clock
        self._stall_s = stall_s
        self._last = clock()
        self.stalls = 0

    def progressed(self) -> None:
        self._last = self._clock()

    def stalled(self) -> bool:
        return self._clock() - self._last >= self._stall_s

    async def on_stall(self, renew: Callable[[], Awaitable[None]] | None, path: str) -> None:
        self.stalls += 1
        if self.stalls > 1:
            raise WeightsError("weights_download_stalled", path)
        if renew is not None:
            await renew()
        self._last = self._clock()
