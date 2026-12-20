"""One GPU collection (dstack AttestGpu) at a time on the box, across customer attests and PPCIe
full_gpu rechecks; never waits for a turn (box_protocol_v1.md "Fresh GPU evidence on request").
After the box hangs up on a collection, nobody calls AttestGpu for BACKOFF_S: hanging up may not
stop dstack's run, and dstack's own limit for one is 300 s."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable

from trishool_miner.agent.attest.dstack import AttestError
from trishool_miner.agent.interfaces import NotQuietError

BACKOFF_S = 300.0
# PPCIe's own collection timeout (ppcie.py): it hangs up on dstack too.
_HUNG_UP_CODES = frozenset({"ppcie_collect_timeout"})


class GpuBusyError(NotQuietError):
    """A GPU collection is running or the box is in its back-off: a recheck answers `busy`."""


class GpuGate:
    def __init__(
        self, monotonic: Callable[[], float] = time.monotonic, backoff_s: float = BACKOFF_S
    ) -> None:
        self._monotonic = monotonic
        self._backoff_s = backoff_s
        self._running = False
        self._blocked_until = 0.0

    def open(self) -> bool:
        return not self._running and self._monotonic() >= self._blocked_until

    @contextlib.asynccontextmanager
    async def hold(self) -> AsyncIterator[None]:
        """The collection's turn, or GpuBusyError at once. Leaving it by a timeout or a cancel
        (the box hung up on dstack) starts the back-off."""
        if not self.open():
            raise GpuBusyError
        self._running = True
        try:
            yield
        except (TimeoutError, asyncio.CancelledError):
            self._back_off()
            raise
        except AttestError as error:
            if error.code in _HUNG_UP_CODES:
                self._back_off()
            raise
        finally:
            self._running = False

    def _back_off(self) -> None:
        self._blocked_until = self._monotonic() + self._backoff_s
