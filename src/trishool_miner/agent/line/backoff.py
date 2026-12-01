"""Reconnect delays (1 s doubling to 60 s, jittered) and main/backup URL selection."""

from __future__ import annotations

import random
from collections.abc import Callable


class Backoff:
    def __init__(
        self,
        base: float = 1.0,
        cap: float = 60.0,
        jitter: float = 0.2,
        backup_after: int = 3,
        main_url: str = "",
        backup_url: str | None = None,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.base = base
        self.cap = cap
        self.jitter = jitter
        self.backup_after = backup_after
        self.main_url = main_url
        self.backup_url = backup_url
        self._rng = rng
        self.failures = 0  # consecutive, across URLs (drives the delay)
        self._url_failures = 0  # consecutive on the current URL
        self.on_backup = False

    def _jittered(self, delay: float) -> float:
        factor = 1.0 + (self._rng() * 2.0 - 1.0) * self.jitter
        return max(delay * factor, 0.5 * self.base)

    def next_url(self) -> str:
        if self.on_backup and self.backup_url:
            return self.backup_url
        return self.main_url

    def failure(self) -> float:
        """Record a failed attempt; returns the delay before the next one."""
        self.failures += 1
        self._url_failures += 1
        delay = min(self.base * 2 ** (self.failures - 1), self.cap)
        if self.backup_url and self._url_failures >= self.backup_after:
            self.on_backup = not self.on_backup
            self._url_failures = 0
        return self._jittered(delay)

    def dropped(self) -> float:
        """An admitted connection ended: counters reset, first redial after ~base."""
        self.reset()
        return self._jittered(self.base)

    def reset(self) -> None:
        self.failures = 0
        self._url_failures = 0
