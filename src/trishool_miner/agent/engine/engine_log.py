"""The engine log that leaves the box: every vLLM line, guarded, start-up and serving, always.

STDLIB ONLY: copied next to supervisor.py in the engine image; the agent imports it too.

Settled (CLAUDE.md, Brewhall #97): never discard engine output, never cut it to a start-up tail.
vLLM runs with request logging off, so its log holds no prompts or answers; this file is the
guard for the paths that setting does not cover:
- DROP: records a vLLM v0.35.0 source audit found can carry request text (DROP_PATTERNS), whole;
  an exception's message (only its type and stack locations stay, unless the message is wholly
  one of vLLM's or torch's fixed texts: CUDA out of memory, EngineDeadError, the step timeout).
- Caps: a line longer than MAX_LINE is cut; a byte bucket (BURST_BYTES, refilled RATE_BYTES a
  minute) bounds the rate. Nothing is dropped silently: a `[trishool] ...` marker says how many.
- Progress-bar redraws (carriage returns) are kept at most every REDRAW_EVERY_S.
The supervisor queues raw lines and a writer thread guards them, so the engine never waits.
Guarded lines go to a small two-file spool in the control dir; the agent reads it (SpoolReader).
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import re
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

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

# Records and lines that can carry request or answer text at INFO and above with request logging
# off: the vLLM v0.35.0 source audit (Brewhall #97), numbered as in the PR's write-up. Searched on
# the line without its process prefix and colour codes; a record that matches goes whole.
DROP_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        # 1 the crash dump: sampling params (stop strings, schemas, grammars), media tensors.
        r"\[dump_input\.py:\d+\] Dumping scheduler output",
        r"\bSchedulerOutput\(|\bNewRequestData\(|\bCachedRequestData\(",
        # 2-3 grammar failures: generated token ids, grammar and text fragments.
        r"\[scheduler\.py:\d+\] Unexpected: grammar rejected tokens ",
        r"\[backend_guidance\.py:\d+\] LLMatcher error: ",
        # 4-6 media: the message part, the customer's URL or object URI.
        r"\[chat_message\.py:\d+\] Skipping multimodal part '",
        r"\[connections\.py:\d+\] HTTP fetch failed for ",
        r"\[s3_transport\.py:\d+\] Could not load ",
        # 7-9 chat template errors, raw tool-call text, model citations.
        r"\[hf\.py:\d+\] Chat template rejected the request: ",
        r"\[harmony\.py:\d+\] Invalid JSON in browser tool call",
        r"\[serving\.py:\d+\] Skipping malformed citation payload: ",
        # 10-12 exception text from the Anthropic/Cohere routes, realtime audio, engine validation.
        r"\[api_router\.py:\d+\] Error in (?:create_messages|count_tokens|/cohere/v2/chat)",
        r"\[connection\.py:\d+\] (?:Error handling event|Unexpected error in connection|"
        r"Failed to decode audio|Error in generation): ",
        r"\[core\.py:\d+\] Request \S+ failed validation: ",
        # 13-15 generated tool-call arguments; every tool or reasoning parser warning and error.
        r"\[utils\.py:\d+\] (?:Tool call arguments '|Tool call has non-simple function name:|"
        r"Non-JSON-representable constant|Dict argument keys are not all literals|"
        r"Unsupported unary operand|Unsupported AST node type)",
        r"^(?:WARNING|ERROR|CRITICAL) \S+ \S+ \[\w+_(?:tool|reasoning)_parser\.py:\d+\] ",
        r"\[mistral\.py:\d+\] (?:Named tool .* not found in tools list|Failed to convert token |"
        r"Truncating tool[_ ]call[_ ]?(?:ID|id))",
        # 16 multimodal ids the client chooses.
        r"\[scheduler\.py:\d+\] (?:Encoder cache entry for multimodal identifier |"
        r"Request \S+ input \d+ \(identifier )",
        # 17-19 request and response logging: off by our flags, dropped if ever on.
        r"\[request_logger\.py:\d+\] ",
        r"\[log_response\.py:\d+\] response_body=",
        r"\[async_llm\.py:\d+\] Request \S+ failed (?:\(bad request\): |\(input error\): |due to )",
        r"\bReceived request\b|\bGenerated response\b",
        # 20 pydantic warnings and errors echo the values they refused.
        r"Pydantic serializer warnings|\binput_value=",
        # Generic shapes of request text, whatever printed them.
        r"\bSamplingParams\(|\bprompt_token_ids\b|\bprompt_embeds\b",
        r"\bdata:[\w/+.-]+;base64,",
        r"https?://(?!127\.0\.0\.1|localhost|0\.0\.0\.0)",
        r"\bRequest body\b|\"(?:messages|prompt|content|input|text|arguments|tools)\"\s*:",
        r"^Exception in callback ",
    )
)
# Exception messages are withheld unless they are wholly one of these: torch, the CUDA runtime
# and vLLM build them from numbers and a fixed vocabulary, never from a request. The vLLM and
# torch texts are quoted from their source (vLLM v0.35.0, Brewhall #173): the crash reasons a
# sealed box must be able to show. The type always stays, whatever the message.
SAFE_EXCEPTION_MESSAGES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        r"CUDA out of memory\.[\w .,;:()%/=-]*",
        r"CUDA error: [a-z ,'-]+",
        r"NCCL error[\w .,:()/-]*",
        r"(?:CPU|cpu) out of memory[\w .,;:()%/=-]*",
        # torch aten/src/ATen/EmptyTensor.cpp: pinned memory asked for on a box with no GPU.
        r"pin_memory=True requires a CUDA or other accelerator backend; no pinned memory "
        r"allocator is available on this system\.",
        # vllm/v1/engine/exceptions.py EngineDeadError.ENGINE_DEAD_MESSAGE.
        r"EngineCore encountered an issue\. See stack trace \(above\) for the root cause\.",
        # vllm/v1/executor/multiproc_executor.py: the step limit; the method is vLLM's own name.
        r"RPC call to [a-z_]{1,64} timed out\.",
        r"Executor failed\.",
        r"One or more workers failed",
        r"Worker failed with KV connector output",
    )
)


def _dropped(text: str) -> bool:
    return any(pattern.search(text) for pattern in DROP_PATTERNS)


class LogGuard:
    """Decides what of the engine's output leaves the box. Pure: fed lines, returns lines.

    A record (a header line and the lines its `\r\n` endings continue) that matches the drop list
    goes whole. Inside a traceback only the frames' locations and the exception's type stay; its
    source lines and message (where pydantic's input_value, tool-call arguments and schema
    fragments show up) are withheld, as is everything after an unsafe message up to the next
    record. Every withheld or dropped line is counted in a marker."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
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

    def _feed_redraw(self, raw: str) -> list[str]:
        if self._dropping or _dropped(_ANSI.sub("", raw)):
            self._withheld += 1
            return []
        if self._clock() - self._redraw_at < REDRAW_EVERY_S:
            self._redraw = raw
            return []
        self._redraw_at, self._redraw = self._clock(), None
        return self._emit(raw)

    def _decide(self, raw: str, continued: bool) -> str | None:
        """The line to keep, or None (withheld)."""
        prefix_match = _PREFIX.match(raw)
        prefix = prefix_match.group(0) if prefix_match else ""
        text = _ANSI.sub("", raw[len(prefix) :])
        header = _HEADER.match(text)
        lead = header.group(0) if header else ""
        message = text[len(lead) :]
        if (header or _UVICORN.match(text)) and not continued:
            self._in_traceback = False  # a new record ends any block
            self._dropping = _dropped(text)
            return None if self._dropping else raw
        if self._dropping:
            return None
        if continued and _dropped(text):
            self._dropping = True
            return None
        if message.startswith(_TRACEBACK_START):
            self._in_traceback = True
            return raw
        if self._in_traceback:
            return self._traceback_line(prefix + lead, message)
        if not message.strip() or continued:
            return raw
        if _PROGRESS.match(message) and not _dropped(message):
            return raw
        if _EXCEPTION.match(message):
            return self._exception_line(prefix, message)
        if _dropped(text):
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
        if not text or any(p.fullmatch(text) for p in SAFE_EXCEPTION_MESSAGES):
            return lead + message
        self._dropping = True
        return f"{lead}{name}: {MARK} message withheld"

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
        guard: LogGuard | None = None,
        wall_ms: Callable[[], int] = lambda: int(time.time() * 1000),
        tick_s: float = 2.0,
    ) -> None:
        self.writer, self.guard = writer, guard or LogGuard()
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
        """Write everything queued so far (tests, and before the supervisor exits)."""
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            if item is not None:
                self._handle(item)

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
