"""Is the serving engine stuck? (slow vs stuck design S1, decision D1, 13 Dec 2026).

Judged by activity, never by how long one answer takes. Every SERVING_CHECK_S the box reads its
engine: `/health` (HEALTH_TIMEOUT_S) and the engine's token counters from `/metrics` (prompt and
generated tokens, totals since it started). The engine is stuck when:

- the box has requests in flight and no token counter moved for NO_PROGRESS_S (a long prefill
  still moves the prompt counter; an unreadable `/metrics` is no progress, since a frozen engine
  answers nothing), or
- `/health` failed HEALTH_FAILS_MAX checks in a row.

With nothing in flight the progress clock does not run: an idle engine is not stuck (the
platform's idle check, S4, tests an idle box). A slow engine moves its counters and is never
called stuck.
"""

from __future__ import annotations

from dataclasses import dataclass

SERVING_CHECK_S = 10.0
HEALTH_TIMEOUT_S = 2.0
NO_PROGRESS_S = 30.0
HEALTH_FAILS_MAX = 3

NO_PROGRESS = "no_progress"
HEALTH_FAILED = "health_failed"


@dataclass(frozen=True)
class EngineLook:
    """One check of the engine: `/health` answered 200 in time; the sum of its prompt and
    generated token counters (None when `/metrics` gave none)."""

    healthy: bool
    tokens: int | None


class ServingWatch:
    def __init__(
        self,
        now: float,
        no_progress_s: float = NO_PROGRESS_S,
        health_fails_max: int = HEALTH_FAILS_MAX,
    ) -> None:
        self._no_progress_s = no_progress_s
        self._health_fails_max = health_fails_max
        self._moved_at = now
        self._tokens: int | None = None
        self._health_fails = 0

    def observe(self, look: EngineLook, in_flight: int, now: float) -> str | None:
        """The reason the engine is stuck (NO_PROGRESS or HEALTH_FAILED), else None."""
        self._health_fails = 0 if look.healthy else self._health_fails + 1
        if look.tokens is not None and look.tokens != self._tokens:
            self._tokens = look.tokens
            self._moved_at = now
        if in_flight <= 0:
            self._moved_at = now  # no work asked: no progress owed
        if self._health_fails >= self._health_fails_max:
            return HEALTH_FAILED
        if now - self._moved_at >= self._no_progress_s:
            return NO_PROGRESS
        return None

    def idle_s(self, now: float) -> int:
        return max(0, int(now - self._moved_at))
