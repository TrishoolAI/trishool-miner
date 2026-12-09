"""Why the engine failed to start, said safely. STDLIB ONLY: also copied next to supervisor.py.

The box is sealed, so nobody can read the engine's log; this gives staff a short reason instead.
Only start-up output is read (the supervisor stops feeding lines once the engine is ready, so no
prompt or answer can reach it), and only lines that match a fixed list of known failures count.
What leaves the box is the reason code, the exit code (and signal) and numbers from fixed named
slots: never any text from the engine.

    {"reason": "gpu_out_of_memory", "exit_code": 137, "signal": "sigkill",
     "numbers": {"tried_mib": 2.0, "gpu_free_mib": 1.05, "weights_mib": 51.2}}

A crash with no known line is `unknown` with the exit code only.
"""

from __future__ import annotations

import re
import signal
from typing import Any

UNKNOWN = "unknown"
MAX_LINE = 2_000  # a longer line is read only this far
MAX_NUMBER = 1_000_000_000

_MEMORY = r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(GiB|MiB)"
_INT = r"([0-9][0-9,]*)"

# (reason, line pattern, the numbers it carries as (slot, group, kind)). The LAST matching line
# before the exit wins: the engine prints the cause last, before its generic wrapper error.
_PATTERNS: list[tuple[str, re.Pattern[str], tuple[tuple[str, int, str], ...]]] = [
    (
        "gpu_out_of_memory",
        re.compile(
            r"CUDA out of memory\.?(?:.*?Tried to allocate " + _MEMORY + r")?"
            r"(?:.*?total capacity of " + _MEMORY + r")?(?:.*?of which " + _MEMORY + r" is free)?"
        ),
        (("tried_mib", 1, "mib"), ("gpu_total_mib", 3, "mib"), ("gpu_free_mib", 5, "mib")),
    ),
    (
        "gpu_out_of_memory",
        re.compile(r"OutOfMemoryError"),
        (),
    ),
    (
        "kv_cache_too_small",
        re.compile(
            r"max seq len \("
            + _INT
            + r"\),? \(?"
            + _MEMORY
            + r" KV cache is needed, which is larger "
            r"than the available KV cache memory \(" + _MEMORY + r"\)"
            r"(?:.*?estimated maximum model length is " + _INT + r")?"
        ),
        (
            ("max_model_len", 1, "int"),
            ("kv_needed_mib", 2, "mib"),
            ("kv_available_mib", 4, "mib"),
            ("estimated_max_len", 6, "int"),
        ),
    ),
    (
        "kv_cache_too_small",
        re.compile(
            r"max seq len \(" + _INT + r"\) is larger than the maximum number of tokens that can "
            r"be stored in KV cache \(" + _INT + r"\)"
        ),
        (("max_model_len", 1, "int"), ("kv_tokens", 2, "int")),
    ),
    (
        "kv_cache_too_small",
        re.compile(r"No available memory for the cache blocks|not enough KV cache", re.I),
        (),
    ),
    (
        "max_model_len_too_large",
        re.compile(
            r"max_model_len \(" + _INT + r"\) is (?:greater|larger) than the derived "
            r"max_model_len \((?:\w+=)?" + _INT + r"?"
        ),
        (("max_model_len", 1, "int"), ("derived_max_len", 2, "int")),
    ),
    (
        "max_model_len_too_large",
        re.compile(r"max_model_len\D{0,40}\(" + _INT + r"\)[^.]{0,80}(?:greater|larger) than"),
        (("max_model_len", 1, "int"),),
    ),
    (
        "unsupported_architecture",
        re.compile(
            r"Model architectures \[.{0,200}\] (?:are not supported|failed to be inspected)"
        ),
        (),
    ),
    (
        "unknown_setting",
        re.compile(r"error: unrecognized arguments|got an unexpected keyword argument"),
        (),
    ),
    (
        "bad_setting_value",
        re.compile(r"error: argument --[a-z0-9-]+: invalid"),
        (),
    ),
    (
        "weights_missing",
        re.compile(
            r"Cannot find any model weights|does not appear to have a file named"
            r"|(?:FileNotFoundError|No such file or directory).*\.(?:safetensors|bin|pt|pth|json)\b"
        ),
        (),
    ),
]

# Start-up facts that are not errors: how much GPU memory the weights and the KV cache took.
_FACTS: list[tuple[re.Pattern[str], tuple[tuple[str, int, str], ...]]] = [
    (re.compile(r"Model loading took " + _MEMORY), (("weights_mib", 1, "mib"),)),
    (re.compile(r"Available KV cache memory: " + _MEMORY), (("kv_cache_mib", 1, "mib"),)),
    (re.compile(r"GPU KV cache size: " + _INT + r" tokens"), (("kv_tokens", 1, "int"),)),
]

REASONS = frozenset({UNKNOWN} | {reason for reason, _, _ in _PATTERNS})
NUMBER_SLOTS = frozenset(
    {slot for _, _, slots in _PATTERNS for slot, _, _ in slots}
    | {slot for _, slots in _FACTS for slot, _, _ in slots}
    | {"host_mem_peak_mib"}
)
SIGNALS = frozenset({"sigkill", "sigsegv", "sigabrt", "sigterm", "sigbus", "sigill", "sigfpe"})


def _number(text: str | None, unit: str | None, kind: str) -> int | None:
    if text is None:
        return None
    try:
        value = float(text.replace(",", ""))
    except ValueError:
        return None
    if kind == "mib" and unit == "GiB":
        value *= 1024
    return round(value)


def _numbers(match: re.Match[str], slots: tuple[tuple[str, int, str], ...]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for slot, group, kind in slots:
        unit = match.group(group + 1) if kind == "mib" else None
        value = _number(match.group(group), unit, kind)
        if value is not None:
            found[slot] = value
    return found


class StartupWatch:
    """Reads one engine run's start-up lines. `ready()` stops it for good: lines after that are
    never looked at, so nothing a customer sent can reach the reason."""

    def __init__(self) -> None:
        self.reason = UNKNOWN
        self.numbers: dict[str, Any] = {}
        self.facts: dict[str, Any] = {}
        self.is_ready = False

    def ready(self) -> None:
        self.is_ready = True

    def feed(self, line: str) -> None:
        if self.is_ready:
            return
        line = line[:MAX_LINE]
        for reason, pattern, slots in _PATTERNS:
            match = pattern.search(line)
            if match:
                self.reason, self.numbers = reason, _numbers(match, slots)
                return
        for pattern, slots in _FACTS:
            match = pattern.search(line)
            if match:
                self.facts.update(_numbers(match, slots))
                return

    def result(
        self, returncode: int | None, host_mem_peak_mib: int | None = None
    ) -> dict[str, Any]:
        """The crash report for this run's exit (`returncode` as Popen gives it)."""
        report: dict[str, Any] = {"reason": self.reason, **exit_of(returncode)}
        if self.reason != UNKNOWN:
            numbers = {**self.facts, **self.numbers}
            if host_mem_peak_mib is not None:
                numbers["host_mem_peak_mib"] = host_mem_peak_mib
            if numbers:
                report["numbers"] = numbers
        return clean(report) or {"reason": UNKNOWN, "exit_code": 0}


def exit_of(returncode: int | None) -> dict[str, Any]:
    """Shell-style exit code (a signal N is 128 + N, so SIGKILL is 137) and the signal's name."""
    if returncode is None:
        return {"exit_code": 0}
    number = -returncode if returncode < 0 else returncode - 128 if returncode > 128 else 0
    found: dict[str, Any] = {"exit_code": 128 + number if returncode < 0 else returncode & 0xFF}
    if number:
        try:
            name = signal.Signals(number).name.lower()
        except ValueError:
            name = ""
        if name in SIGNALS:
            found["signal"] = name
    return found


def clean(report: Any) -> dict[str, Any] | None:
    """The report with only allowed codes and numbers, or None if it isn't one. Both sides of the
    control dir run it: a report is never passed on unchecked."""
    if not isinstance(report, dict):
        return None
    reason, code = report.get("reason"), report.get("exit_code")
    if reason not in REASONS or isinstance(code, bool) or not isinstance(code, int):
        return None
    if not 0 <= code <= 255:
        return None
    out: dict[str, Any] = {"reason": reason, "exit_code": code}
    if report.get("signal") in SIGNALS:
        out["signal"] = report["signal"]
    numbers = report.get("numbers")
    if isinstance(numbers, dict):
        kept = {
            slot: value
            for slot, value in numbers.items()
            if slot in NUMBER_SLOTS
            and isinstance(value, int)
            and not isinstance(value, bool)
            and 0 <= value <= MAX_NUMBER
        }
        if kept:
            out["numbers"] = dict(sorted(kept.items()))
    return out
