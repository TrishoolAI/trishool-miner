"""Reconnect delays and main/backup URL selection.

The wait before try n is a random time from `base` up to min(base * 2^(n-1), cap): 1, 2, 4, 8,
then at most 10 s by default, so many boxes never redial in step. After a refusal that isn't
final, the waits double from 30 s to at most 15 minutes, each from half to all of that: every
try is a full proof the platform checks again, so a box whose proof keeps failing must not
redial in a tight loop, and it still comes back on its own once the cause clears.

A box stood down for a permanent refusal re-checks after 1, 2 and 5 minutes, then every 15
minutes, each wait from four fifths to all of that: the platform may change its mind (a new
allowed image, a settings change, a restored miner), so a fix is picked up within minutes, and a
box that stays refused costs one re-check every 15 minutes. The cap stays a true upper bound.
"""

from __future__ import annotations

import random
from collections.abc import Callable

REFUSED_FIRST_S = 30.0
REFUSED_CAP_S = 900.0
STANDDOWN_FIRST_S = 60.0
STANDDOWN_CAP_S = 900.0
# The first re-checks after a stand-down, as multiples of the first wait (1, 2 and 5 minutes by
# default); every later one waits the cap.
STANDDOWN_LADDER = (1, 2, 5)
STANDDOWN_JITTER = 0.2  # a stood-down wait is from (1 - this) of its step up to the step


class Backoff:
    def __init__(
        self,
        base: float = 1.0,
        cap: float = 10.0,
        backup_after: int = 3,
        main_url: str = "",
        backup_url: str | None = None,
        rng: Callable[[], float] = random.random,
        refused_first: float = REFUSED_FIRST_S,
        refused_cap: float = REFUSED_CAP_S,
        standdown_first: float = STANDDOWN_FIRST_S,
        standdown_cap: float = STANDDOWN_CAP_S,
    ) -> None:
        self.base = base
        self.cap = cap
        self.backup_after = backup_after
        self.main_url = main_url
        self.backup_url = backup_url
        self._rng = rng
        self.refused_first = refused_first
        self.refused_cap = max(refused_cap, refused_first)
        self.standdown_first = standdown_first
        self.standdown_cap = max(standdown_cap, standdown_first)
        self.failures = 0  # consecutive, across URLs (drives the delay)
        self.refusals = 0  # consecutive refusals that were not final
        self.standdowns = 0  # consecutive permanent refusals (stood down, re-checking)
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

    def refused(self) -> float:
        """A refusal that may clear (a check the platform can redo, a verifier that was down):
        wait `refused_first` doubling to `refused_cap`, each from half to all of that."""
        step = min(self.refused_first * 2 ** min(self.refusals, 32), self.refused_cap)
        self.refusals += 1
        return step * (0.5 + 0.5 * self._rng())

    def stood_down(self) -> float:
        """A permanent refusal: wait 1, 2 and 5 times `standdown_first`, then `standdown_cap`,
        before the next re-check, each capped and from four fifths to all of that."""
        if self.standdowns < len(STANDDOWN_LADDER):
            step = min(self.standdown_first * STANDDOWN_LADDER[self.standdowns], self.standdown_cap)
        else:
            step = self.standdown_cap
        self.standdowns += 1
        return step * (1.0 - STANDDOWN_JITTER * (1.0 - self._rng()))

    def dropped(self) -> float:
        """An admitted connection ended: counters reset, the first redial comes after `base`."""
        self.reset()
        return self._delay(self.base)

    def reset(self) -> None:
        self.failures = 0
        self.refusals = 0
        self.standdowns = 0
        self._url_failures = 0
