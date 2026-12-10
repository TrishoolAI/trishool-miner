"""The engine's start-up phase and CPU time (out-of-step N2, N5). STDLIB ONLY: also copied next to
supervisor.py.

Read from start-up output only, like crash_reason: after `ready()` no line is looked at. What
leaves the box is a word from a fixed list and two counter numbers, never engine text. vLLM runs
at WARNING level here, so mostly its progress bars (weight shards, CUDA graphs) are seen; the
compile and KV-cache lines show only if a release raises the level. Unknown lines keep the phase.

    {"phase": "loading_weights", "done": 9, "total": 20}
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

MAX_LINE = 2_000
MAX_COUNT = 1_000_000

_COUNTER = r".*?\b([0-9]{1,12})/([0-9]{1,12})\b"
# (phase, pattern, has a done/total counter). The first match wins.
_PATTERNS: list[tuple[str, re.Pattern[str], bool]] = [
    ("loading_weights", re.compile(r"Loading safetensors checkpoint shards" + _COUNTER), True),
    ("loading_weights", re.compile(r"Loading safetensors checkpoint shards"), False),
    ("capturing_graphs", re.compile(r"Capturing CUDA graph" + _COUNTER), True),
    ("capturing_graphs", re.compile(r"Capturing CUDA graph"), False),
    ("compiling", re.compile(r"torch\.compile|Compiling a graph"), False),
    ("kv_cache_ready", re.compile(r"KV cache size|# GPU blocks"), False),
]


class StartPhase:
    def __init__(self) -> None:
        self._phase = "process_started"
        self._counter: tuple[int, int] | None = None
        self._ready = False

    def ready(self) -> None:
        self._ready = True
        self._phase, self._counter = "api_up", None

    def feed(self, line: str) -> None:
        if self._ready:
            return
        line = line[:MAX_LINE]
        for phase, pattern, counted in _PATTERNS:
            match = pattern.search(line)
            if match:
                self._phase, self._counter = phase, _counter(match) if counted else None
                if (
                    phase == "loading_weights"
                    and self._counter
                    and self._counter[0] == self._counter[1]
                ):
                    self._phase = "weights_loaded"
                return

    def report(self) -> dict[str, Any]:
        report: dict[str, Any] = {"phase": self._phase}
        if self._counter is not None:
            report["done"], report["total"] = self._counter
        return report


def _counter(match: re.Match[str]) -> tuple[int, int] | None:
    done, total = int(match.group(1)), int(match.group(2))
    if 0 < total <= MAX_COUNT and done <= total:
        return done, total
    return None


def engine_cpu_ticks(session: int, proc_dir: Path = Path("/proc")) -> int:
    """CPU time (clock ticks: user + system, with waited-for children) of every process in the
    engine's session. The supervisor's own polling is outside it, so only engine work moves it.
    A process that ends while it is read is skipped."""
    total = 0
    for entry in proc_dir.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            text = (entry / "stat").read_text()
        except OSError:
            continue
        fields = text[text.rfind(")") + 2 :].split()
        if len(fields) > 14 and fields[3] == str(session):
            total += sum(int(value) for value in fields[11:15])
    return total
