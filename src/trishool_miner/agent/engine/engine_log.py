"""The engine log that leaves the box: every vLLM line, guarded, start-up and serving, always.

STDLIB ONLY: copied next to supervisor.py in the engine image; the agent imports it too.

Settled: never discard engine output, never cut it to a start-up tail.
vLLM runs with request logging off, so its log holds no prompts or answers; this file is the
guard for the paths that setting does not cover:
- DROP, by the audited ruleset of the engine's own vLLM version (engine_log_rules): records that
  version's source audit found can carry request text, whole; an exception's message (only its
  type and stack locations stay, unless the message is wholly one of the version's fixed texts:
  CUDA out of memory, EngineDeadError, the step timeout). A version with no ruleset: every line
  is withheld (counted), never guessed.
- The Rust front end (an image profile's `rust_frontend`): its own lines pass only when wholly one
  of its version's audited fixed messages (an allow-list), and a plain line with neither process
  prefix nor record header is withheld (its panics and multi-line values print so).
- Caps: a line longer than MAX_LINE is cut; a byte bucket (BURST_BYTES, refilled RATE_BYTES a
  minute) bounds the rate. Nothing is dropped silently: a `[trishool] ...` marker says how many.
- Progress-bar redraws (carriage returns) are kept at most every REDRAW_EVERY_S.
The supervisor queues raw lines and a writer thread guards them, so the engine never waits.
Guarded lines go to a small two-file spool in the control dir; the agent reads it (SpoolReader).
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import os
import queue
import re
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

if __package__:
    from . import engine_log_rules
else:  # flat next to supervisor.py in the engine image
    import engine_log_rules  # type: ignore[import-not-found,no-redef,unused-ignore]

Ruleset = engine_log_rules.Ruleset
ruleset_for = engine_log_rules.ruleset_for

MAX_LINE = 2000
BURST_BYTES = 256 * 1024
RATE_BYTES = 32 * 1024  # a minute
REDRAW_EVERY_S = 5.0
QUEUE_MAX = 10_000
SPOOL_DIR = "engine_log"
SPOOL_MAX_BYTES = 512 * 1024  # current.jsonl + previous.jsonl: about 1 MiB on disk
MARK = "[trishool]"

# vLLM's subprocesses prefix every line they print: `(APIServer pid=7) `, `(EngineCore_DP0 pid=9) `.
_PREFIX = re.compile(r"^\([^()]+ pid=\d+\) ")
# The Rust front end (vllm-rs), when the image profile serves through it.
_RUST_PREFIX = "(RustFrontend pid="
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
# vLLM's record header (INFO: file name only). Every line of a multi-line record repeats it, and
# every line but the record's last ends in `\r\n` (vLLM's formatter).
_HEADER = re.compile(
    r"^(?:DEBUG|INFO|WARNING|ERROR|CRITICAL) \d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)? \[[^\]\s]+:\d+\] "
)
_UVICORN = re.compile(r"^(?:DEBUG|INFO|WARNING|ERROR|CRITICAL|TRACE):\s+")
# A progress bar (tqdm): `Loading safetensors checkpoint shards:  50% Completed | 1/2 [...]`.
_PROGRESS = re.compile(r"^[^\n]{0,200}\d{1,3}%(?: Completed)? ?\|")
_TRACEBACK_START = (
    "Traceback (most recent call last):",
    "+ Exception Group Traceback",
    "During handling of the above exception, another exception occurred:",
    "The above exception was the direct cause of the following exception:",
)
_FRAME = re.compile(r'^\s+File "[^"]*", line \d+, in [\w<>.]+$')
# The last line of a traceback: the exception's type, then its message (withheld).
_EXCEPTION = re.compile(
    r"^((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception|Exit|Interrupt|Warning|Group|Timeout|"
    r"Cancelled|StopIteration))(?::|$)"
)


class LogGuard:
    """Decides what of the engine's output leaves the box. Pure: fed lines, returns lines.

    A record (a header line and the lines its `\r\n` endings continue) that matches the drop list
    goes whole. Inside a traceback only the frames' locations and the exception's type stay; its
    source lines and message (where pydantic's input_value, tool-call arguments and schema
    fragments show up) are withheld, as is everything after an unsafe message up to the next
    record. Every withheld or dropped line is counted in a marker."""

    def __init__(self, rules: Ruleset | None, clock: Callable[[], float] = time.monotonic) -> None:
        self._rules = rules  # None: this vLLM version has no audited ruleset, withhold all
        self._clock = clock
        self._tokens = float(BURST_BYTES)
        self._refilled_at = clock()
        self._withheld = 0
        self._rate_dropped = 0
        self._queue_dropped = 0
        self._dropping = False  # the current record or block is withheld
        self._in_traceback = False
        self._continues = False  # the previous line ended in `\r\n`: this one continues it
        self._redraw: str | None = None
        self._redraw_at = float("-inf")

    def feed(self, raw: str, ending: str = "\n") -> list[str]:
        """One line of engine output and what ended it: `\n`, `\r\n` (the record goes on) or
        `\r` (a progress bar redrawing itself)."""
        if self._rules is None:
            self._withheld += 1
            return []
        if ending == "\r":
            return self._feed_redraw(raw)
        self._redraw = None  # the bar's newline-ended line is its final state
        continued, self._continues = self._continues, ending == "\r\n"
        kept = self._decide(raw, continued)
        if kept is None:
            self._withheld += 1  # the marker goes out with the next line kept, or on tick
            return []
        return self._emit(kept)

    def queue_overflow(self, count: int) -> None:
        self._queue_dropped += count

    def tick(self) -> list[str]:
        """Markers waiting for a next line, and a redraw held back: called every few seconds."""
        out = self._markers()
        if self._redraw is not None and self._clock() - self._redraw_at >= REDRAW_EVERY_S:
            out += self._emit(self._redraw)
            self._redraw_at, self._redraw = self._clock(), None
        return out

    # ---- deciding ---------------------------------------------------------------------------

    def _dropped(self, text: str) -> bool:
        assert self._rules is not None  # noqa: S101 - feed withholds everything without rules
        return any(pattern.search(text) for pattern in self._rules.drop)

    def _feed_redraw(self, raw: str) -> list[str]:
        if self._dropping or self._dropped(_ANSI.sub("", raw)):
            self._withheld += 1
            return []
        if self._clock() - self._redraw_at < REDRAW_EVERY_S:
            self._redraw = raw
            return []
        self._redraw_at, self._redraw = self._clock(), None
        return self._emit(raw)

    def _decide(self, raw: str, continued: bool) -> str | None:
        """The line to keep, or None (withheld)."""
        # vllm-rs colours its prefix too, so the prefix is read after the colours are gone.
        plain = _ANSI.sub("", raw)
        prefix_match = _PREFIX.match(plain)
        prefix = prefix_match.group(0) if prefix_match else ""
        text = plain[len(prefix) :]
        assert self._rules is not None  # noqa: S101 - feed withholds everything without rules
        if self._rules.rust_keep and prefix.startswith(_RUST_PREFIX):
            # An allow-list: a line of vllm-rs not wholly one of its audited fixed messages goes,
            # with the plain lines that may continue it.
            self._in_traceback = False
            self._dropping = not any(p.fullmatch(text) for p in self._rules.rust_keep)
            return None if self._dropping else plain
        header = _HEADER.match(text)
        lead = header.group(0) if header else ""
        message = text[len(lead) :]
        if (header or _UVICORN.match(text)) and not continued:
            self._in_traceback = False  # a new record ends any block
            self._dropping = self._dropped(text)
            return None if self._dropping else raw
        if self._dropping:
            return None
        if continued and self._dropped(text):
            self._dropping = True
            return None
        if message.startswith(_TRACEBACK_START):
            self._in_traceback = True
            return raw
        if self._in_traceback:
            return self._traceback_line(prefix + lead, message)
        if not message.strip() or continued:
            return raw
        if _PROGRESS.match(message) and not self._dropped(message):
            return raw
        if _EXCEPTION.match(message):
            return self._exception_line(prefix, message)
        if self._dropped(text) or (self._rules.strict_plain and not prefix and not header):
            self._dropping = True
            return None
        return raw

    def _traceback_line(self, lead: str, message: str) -> str | None:
        """Inside a traceback only the frames' locations stay; the source lines shown under them
        and the exception's message (which can quote the input) are withheld."""
        if _FRAME.match(message):
            return lead + message
        if not message.strip() or message.startswith((" ", "|", "+")):
            return None  # source and caret lines, exception-group borders
        self._in_traceback = False
        if _EXCEPTION.match(message):
            return self._exception_line(lead, message)
        self._dropping = True
        return None

    def _exception_line(self, lead: str, message: str) -> str:
        """`Type: message`: the type stays; the message only when it is a known-safe one. An
        unsafe message's further lines go too, up to the next record."""
        exception = _EXCEPTION.match(message)
        assert exception is not None  # noqa: S101 - callers matched it
        name, text = exception.group(1), message[exception.end() :].strip()
        if not text or self._safe(text):
            return lead + message
        self._dropping = True
        return f"{lead}{name}: {MARK} message withheld"

    def _safe(self, message: str) -> bool:
        assert self._rules is not None  # noqa: S101 - feed withholds everything without rules
        return any(pattern.fullmatch(message) for pattern in self._rules.safe_messages)

    # ---- caps -------------------------------------------------------------------------------

    def _emit(self, line: str) -> list[str]:
        if len(line) > MAX_LINE:
            line = f"{line[:MAX_LINE]} {MARK} cut {len(line) - MAX_LINE} chars"
        cost = len(line.encode("utf-8", "replace")) + 1
        self._refill()
        if cost > self._tokens:
            self._rate_dropped += 1
            return []
        self._tokens -= cost
        return [*self._markers(), line]

    def _refill(self) -> None:
        now = self._clock()
        self._tokens = min(BURST_BYTES, self._tokens + (now - self._refilled_at) * RATE_BYTES / 60)
        self._refilled_at = now

    def _markers(self) -> list[str]:
        out = []
        if self._withheld:
            out.append(f"{MARK} {self._withheld} lines withheld by the privacy guard")
            self._withheld = 0
        if self._rate_dropped:
            self._refill()
            if self._tokens >= 1024:  # say it once the bucket has room again
                out.append(
                    f"{MARK} {self._rate_dropped} lines dropped "
                    f"(rate cap {RATE_BYTES // 1024} KiB/min)"
                )
                self._rate_dropped = 0
        if self._queue_dropped:
            out.append(f"{MARK} {self._queue_dropped} lines dropped (engine output outran the log)")
            self._queue_dropped = 0
        return out


class SpoolWriter:
    """Appends guarded lines to `<control>/engine_log/current.jsonl`, rotating to previous.jsonl
    at SPOOL_MAX_BYTES. One JSON record a line: run, seq (from 1 per run), ts (unix ms), line."""

    def __init__(self, control_dir: Path, run: str, max_bytes: int = SPOOL_MAX_BYTES) -> None:
        self.dir = control_dir / SPOOL_DIR
        self.run, self.max_bytes, self.seq = run, max_bytes, 0

    def write(self, ts_ms: int, line: str) -> None:
        if self.seq == 0:
            self.dir.mkdir(parents=True, exist_ok=True)
            os.chmod(self.dir, 0o755)  # noqa: S103 - the non-root agent reads it
        self.seq += 1
        record = json.dumps(
            {"run": self.run, "seq": self.seq, "ts": ts_ms, "line": line}, ensure_ascii=False
        )
        current = self.dir / "current.jsonl"
        with contextlib.suppress(FileNotFoundError):
            if current.stat().st_size >= self.max_bytes:
                os.replace(current, self.dir / "previous.jsonl")
        fd = os.open(current, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, (record + "\n").encode("utf-8", "replace"))
        finally:
            os.close(fd)


class EngineLog:
    """The supervisor's side: `take` queues a raw line (never blocks), a writer thread guards it
    and writes what is kept. `note` writes one of our own lines (states, phases, exit codes)."""

    def __init__(
        self,
        writer: SpoolWriter,
        guard: LogGuard,
        wall_ms: Callable[[], int] = lambda: int(time.time() * 1000),
        tick_s: float = 2.0,
    ) -> None:
        self.writer, self.guard = writer, guard
        self._wall_ms, self._tick_s = wall_ms, tick_s
        self._queue: queue.Queue[tuple[int, str, str] | None] = queue.Queue(QUEUE_MAX)
        self._lock = threading.Lock()
        self._overflow = 0
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="engine-log", daemon=True)
        self._thread.start()

    def take(self, raw: str, ending: str = "\n") -> None:
        try:
            self._queue.put_nowait((self._wall_ms(), raw, ending))
        except queue.Full:
            with self._lock:
                self._overflow += 1

    def note(self, text: str) -> None:
        self.take(f"{MARK} {text}")

    def drain(self) -> None:
        """Write everything queued so far, then the counts still owed (tests, and before the
        supervisor exits: lines withheld with nothing kept after them are still said)."""
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                self._handle(item)
        self._write(self._wall_ms(), self.guard.tick())

    def _run(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=self._tick_s)
            except queue.Empty:
                item = None
            if item is None:
                self._write(self._wall_ms(), self.guard.tick())
            else:
                self._handle(item)

    def _handle(self, item: tuple[int, str, str]) -> None:
        ts, raw, ending = item
        if raw.startswith(MARK):
            self._write(ts, [raw])  # ours: states and codes, never engine text
        else:
            self._write(ts, self.guard.feed(raw, ending))
        if self._queue.empty():  # caught up: say what did not fit while we were behind
            with self._lock:
                overflow, self._overflow = self._overflow, 0
            if overflow:
                self.guard.queue_overflow(overflow)
                self._write(ts, self.guard.tick())

    def _write(self, ts: int, lines: list[str]) -> None:
        for line in lines:
            try:
                self.writer.write(ts, line)
            except OSError:
                return  # a full or missing disk stops the log, never the engine


def installed_vllm_version() -> str | None:
    """The vLLM this engine runs, from its installed package metadata (never imports vLLM).

    It must match `_version.py`, which the image build check gates on. A source build's label is
    part of that ("0.1.dev26450+g3f71d086c" is audited whole); a wheel's build label ("0.35.0+cpu"
    in the CPU wheel's metadata only) is not, so an unaudited labelled version drops its label."""
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return None
    if version in engine_log_rules.RULESETS:
        return version
    return version.split("+", 1)[0]


def split_output(pending: bytes) -> tuple[list[tuple[bytes, str]], bytes]:
    """Engine output cut into lines, each with what ended it (`\n`, `\r\n`: vLLM's record goes
    on, `\r`: a progress bar redraws), and the unfinished rest."""
    out: list[tuple[bytes, str]] = []
    start = 0
    for match in re.finditer(rb"\r\n|\r|\n", pending):
        out.append((pending[start : match.start()], match.group(0).decode()))
        start = match.end()
    return out, pending[start:]


class SpoolReader:
    """The agent's side: new records since the last read, across a rotation. The first read also
    takes previous.jsonl (a restarted agent sends the spool again; the platform keeps one copy
    per run and seq). A record cut by a write still in progress waits for its line break."""

    def __init__(self, control_dir: Path) -> None:
        self.dir = control_dir / SPOOL_DIR
        self._inode: int | None = None  # current.jsonl's, as last read
        self._offset = 0

    def read(self, limit: int = 2000) -> list[dict[str, Any]]:
        try:
            current_inode = (self.dir / "current.jsonl").stat().st_ino
        except FileNotFoundError:
            return []
        out: list[dict[str, Any]] = []
        if self._inode != current_inode:
            # First read, or rotated since: what is left of the file we were reading (or all of
            # previous.jsonl on a first read) comes first.
            previous = self.dir / "previous.jsonl"
            with contextlib.suppress(FileNotFoundError):
                if self._inode is None or previous.stat().st_ino == self._inode:
                    start = self._offset if self._inode is not None else 0
                    out, offset = _read_from(previous, start, limit)
                    if len(out) >= limit:
                        self._inode = self._inode or previous.stat().st_ino
                        self._offset = offset
                        return out
            self._inode, self._offset = current_inode, 0
        more, self._offset = _read_from(self.dir / "current.jsonl", self._offset, limit - len(out))
        return out + more


def _read_from(path: Path, offset: int, limit: int) -> tuple[list[dict[str, Any]], int]:
    out: list[dict[str, Any]] = []
    with open(path, "rb") as handle:
        handle.seek(offset)
        for raw in _lines(handle):
            if len(out) >= limit:
                break
            offset += len(raw)
            with contextlib.suppress(ValueError):
                record = json.loads(raw)
                if _record_ok(record):
                    out.append(record)
    return out, offset


def _lines(handle: Any) -> Iterator[bytes]:
    for raw in handle:
        if not raw.endswith(b"\n"):
            return  # still being written
        yield raw


def _record_ok(record: Any) -> bool:
    return (
        isinstance(record, dict)
        and isinstance(record.get("run"), str)
        and isinstance(record.get("seq"), int)
        and isinstance(record.get("ts"), int)
        and isinstance(record.get("line"), str)
    )
