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
import time
from collections.abc import Callable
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
        "unsupported_gpu_arch",
        re.compile(
            r"no kernel image is available for execution on the device"
            r"|is only supported on GPUs with compute capability"
        ),
        (),
    ),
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
        # SGLang (TEE test 24 Dec): its name for the setting is context_length.
        "max_model_len_too_large",
        re.compile(
            r"context_length \(" + _INT + r"\) is greater than the derived "
            r"context_length \(" + _INT + r"\)"
        ),
        (("max_model_len", 1, "int"), ("derived_max_len", 2, "int")),
    ),
    (
        # SGLang: its static memory share leaves no room for the KV cache (TEE test 24 Dec; it
        # exits 137, killed by its own clean-up) or too little (pool_configurator.py, 1.0.1).
        "kv_cache_too_small",
        re.compile(
            r"Loaded weights leave no GPU memory for the KV cache"
            r"|Not enough memory\. Please try to increase --mem-fraction-static"
        ),
        (),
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
        "cuda_error",
        re.compile(r"CUDA error|CUBLAS_STATUS_|CUDNN_STATUS_|cudaError[A-Z]"),
        (),
    ),
    (
        "nccl_error",
        re.compile(r"NCCL error|nccl(?:Internal|System|UnhandledCuda|Invalid|Remote)Error"),
        (),
    ),
    (
        "weights_corrupt",
        re.compile(
            r"SafetensorError|Error while deserializing header|HeaderTooLarge"
            r"|MetadataIncompleteBuffer|invalid load key|PytorchStreamReader failed"
        ),
        (),
    ),
    (
        "model_config_invalid",
        re.compile(
            r"validation errors? for (?:Model|Vllm|Cache|Parallel|Scheduler|Load|Device)Config"
            r"|Unrecognized model in"
        ),
        (),
    ),
    (
        "port_in_use",
        re.compile(r"Address already in use|\[Errno 98\]"),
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
    # SGLang prints GB for bytes / 2**30.
    (
        re.compile(r"Load weight end\..*?mem usage=([0-9]+(?:\.[0-9]+)?) (GB)"),
        (("weights_mib", 1, "mib"),),
    ),
    (re.compile(r"KV Cache is allocated\..*?#tokens: " + _INT), (("kv_tokens", 1, "int"),)),
]

# No known line, but the engine was ended by a signal (the host's OOM killer, a kill).
ENGINE_KILLED = "engine_killed"
REASONS = frozenset({UNKNOWN, ENGINE_KILLED} | {reason for reason, _, _ in _PATTERNS})
# After the engine is ready only these are looked for (operator 10 Dec): a crash while serving,
# never a request line. The code alone leaves the box, like every other reason.
CRASH_MARKERS = frozenset({"gpu_out_of_memory", "cuda_error", "nccl_error"})
# While serving, a line is only matched when it holds one of these words (a substring check, so
# a flood of output costs next to nothing), and a match only names the crash if the engine exits
# within MARKER_WINDOW_S of it: a customer who makes the engine print one cannot label a later exit.
MARKER_WORDS = ("CUDA", "NCCL", "nccl", "OutOfMemory", "out of memory", "CUBLAS", "CUDNN", "cuda")
MARKER_WINDOW_S = 10.0
# The engine's own process lives on but a child of it died (SGLang: its watchdog sees the child
# exit, then the main process is asked to clean up). TEE test 24 Dec: at start-up that clean-up
# hung for 12 minutes with /health failing, then the engine exited 0. Matched only at the start of
# a line in the engine's log format (`[time process] ERROR [file.py:line] ...`), never mid-line.
_CHILD_DIED = re.compile(
    r"^\[[^\]\n]{1,80}\] ERROR \[(?:watchdog|engine|request_dump)\.py:\d+\] "
    r"(?:Subprocess \w+ \(pid=\d+\) crashed with exit code -?\d+"
    r"|Received sigquit from a child process)"
)


def child_died(line: str) -> bool:
    """The engine says one of its child processes died (it may not exit by itself)."""
    return _CHILD_DIED.match(line[:MAX_LINE]) is not None


# The start-up phase reached (box protocol engine_phase list; a test keeps them equal).
PHASES = frozenset(
    {
        "process_started",
        "loading_weights",
        "weights_loaded",
        "compiling",
        "capturing_graphs",
        "kv_cache_ready",
        "api_up",
    }
)
_SHARD_PHASES = frozenset({"loading_weights", "weights_loaded"})
NUMBER_SLOTS = frozenset(
    {slot for _, _, slots in _PATTERNS for slot, _, _ in slots}
    | {slot for _, slots in _FACTS for slot, _, _ in slots}
    | {"host_mem_peak_mib", "shards_loaded", "shards_total", "gpu_mem_used_mib"}
)
SIGNALS = frozenset({"sigkill", "sigsegv", "sigabrt", "sigterm", "sigbus", "sigill", "sigfpe"})


def _number(text: str | None, unit: str | None, kind: str) -> int | None:
    if text is None:
        return None
    try:
        value = float(text.replace(",", ""))
    except ValueError:
        return None
    if kind == "mib" and unit in ("GiB", "GB"):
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
    """Reads one engine run's lines in memory. Before `ready()`: every known failure and the
    start-up facts. After it: crash markers only (CRASH_MARKERS), never facts or anything else.
    Only a code and named numbers ever leave, so nothing a customer sent can reach the report."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._marker_at: float | None = None
        self.reason = UNKNOWN
        self.numbers: dict[str, Any] = {}
        self.facts: dict[str, Any] = {}
        self.is_ready = False

    def ready(self) -> None:
        """The start worked: a cause seen so far was a warning it survived, never the cause of a
        later crash. Start-up facts (memory numbers) stay."""
        self.is_ready = True
        self.reason, self.numbers = UNKNOWN, {}

    def feed(self, line: str) -> None:
        line = line[:MAX_LINE]
        if self.is_ready and not any(word in line for word in MARKER_WORDS):
            return
        for reason, pattern, slots in _PATTERNS:
            if self.is_ready and reason not in CRASH_MARKERS:
                continue
            match = pattern.search(line)
            if match:
                self.reason, self.numbers = reason, _numbers(match, slots)
                if self.is_ready:
                    self._marker_at = self._clock()
                return
        if self.is_ready:
            return
        for pattern, slots in _FACTS:
            match = pattern.search(line)
            if match:
                self.facts.update(_numbers(match, slots))
                return

    def result(
        self,
        returncode: int | None,
        host_mem_peak_mib: int | None = None,
        phase: dict[str, Any] | None = None,
        ended_by_us: bool = False,
    ) -> dict[str, Any]:
        """The crash report for this run's exit (`returncode` as Popen gives it). `phase`: the
        start-up phase reached (start_phase's report), with the shards loaded if it counts them.
        `ended_by_us`: the supervisor's own kill (a dead child), so the signal is no cause."""
        exited = exit_of(returncode)
        reason = self.reason
        stale = self._marker_at is not None and self._clock() - self._marker_at > MARKER_WINDOW_S
        if stale:
            reason, self.numbers = UNKNOWN, {}
        if reason == UNKNOWN and "signal" in exited and not ended_by_us:
            reason = ENGINE_KILLED
        report: dict[str, Any] = {"reason": reason, **exited}
        if phase and phase.get("phase") in PHASES:
            report["phase"] = phase["phase"]
        if reason != UNKNOWN:
            numbers = {**self.facts, **self.numbers}
            if host_mem_peak_mib is not None:
                numbers["host_mem_peak_mib"] = host_mem_peak_mib
            if phase and phase.get("phase") in _SHARD_PHASES and "total" in phase:
                numbers["shards_loaded"], numbers["shards_total"] = phase["done"], phase["total"]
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
    if report.get("phase") in PHASES:
        out["phase"] = report["phase"]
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
