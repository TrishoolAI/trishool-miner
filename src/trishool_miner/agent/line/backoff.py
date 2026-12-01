"""Reconnect delays and main/backup URL selection.

The wait before try n is a random time from `base` up to min(base * 2^(n-1), cap): 1, 2, 4, 8,
then at most 10 s by default, so many boxes never redial in step.
"""

from __future__ import annotations

import random
from collections.abc import Callable


class Backoff:
    def __init__(
        self,
        base: float = 1.0,
        cap: float = 10.0,
        backup_after: int = 3,
        main_url: str = "",
        backup_url: str | None = None,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.base = base
        self.cap = cap
        self.backup_after = backup_after
        self.main_url = main_url
        self.backup_url = backup_url
        self._rng = rng
        self.failures = 0  # consecutive, across URLs (drives the delay)
        self._url_failures = 0  # consecutive on the current URL
        self.on_backup = False

    def _delay(self, ceiling: float) -> float:
        ceiling = max(ceiling, self.base)
        return self.base + self._rng() * (ceiling - self.base)

    def next_url(self) -> str:
        if self.on_backup and self.backup_url:
            return self.backup_url
        return self.main_url

    def failure(self, retry_after_s: float = 0.0) -> float:
        """Record a failed attempt; returns the delay before the next one. A platform
        `Retry-After` is a floor."""
        self.failures += 1
        self._url_failures += 1
        ceiling = min(self.base * 2 ** (self.failures - 1), self.cap)
        if self.backup_url and self._url_failures >= self.backup_after:
            self.on_backup = not self.on_backup
            self._url_failures = 0
        return max(self._delay(ceiling), retry_after_s)

    def dropped(self) -> float:
        """An admitted connection ended: counters reset, the first redial comes after `base`."""
        self.reset()
        return self._delay(self.base)

    def reset(self) -> None:
        self.failures = 0
        self._url_failures = 0
