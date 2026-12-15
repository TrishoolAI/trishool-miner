"""A download's speed over the last ~30 s, from (monotonic time, bytes on disk) readings.

Whole bytes per second, never negative (a file that restarts from 0 lowers the count); None
until two readings span some time. Kept in memory for one load only.
"""

from __future__ import annotations

from collections import deque

WINDOW_S = 30.0


class DownloadRate:
    def __init__(self, window_s: float = WINDOW_S) -> None:
        self._window_s = window_s
        self._readings: deque[tuple[float, int]] = deque()

    def note(self, now: float, bytes_done: int) -> None:
        self._readings.append((now, bytes_done))
        # Keep one reading at or before the window's start, so the speed spans the full window.
        while len(self._readings) > 2 and self._readings[1][0] <= now - self._window_s:
            self._readings.popleft()

    def bytes_per_s(self) -> int | None:
        if len(self._readings) < 2:
            return None
        (first_at, first_bytes), (last_at, last_bytes) = self._readings[0], self._readings[-1]
        if last_at <= first_at:
            return None
        return max(round((last_bytes - first_bytes) / (last_at - first_at)), 0)

    def reset(self) -> None:
        self._readings.clear()
