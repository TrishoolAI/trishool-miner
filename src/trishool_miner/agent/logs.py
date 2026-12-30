"""Privacy-preserving logging: JSON lines on stderr, whitelisted metadata only.

Never log message bodies, prompts, answers, keys or the Miner Key. A logged exception keeps
its type and its stack as code locations only (file:line function), never its message,
arguments or source lines: those can carry request data.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import traceback
from typing import Any

ALLOWED_FIELDS = frozenset(
    {
        "request_id",
        # Admission decisions (agent/serve/admission.py): check names and token counts only.
        "check",
        "queued",
        "limit",
        "prompt_tokens",
        "cached_tokens",
        "reserve",
        "need",
        "free",
        "booked",
        "headroom_pct",
        "idle_protected",
        "in_flight",
        "max_in_flight",
        "names",
        "server_id",
        "code",
        "gpu_code",
        "step",
        "seq",
        "type",
        "bytes",
        "bytes_freed",
        "bytes_expected",
        "free_bytes",
        "reason",
        "session_id",
        "state",
        "beat",
        "delay_s",
        "attempt",
        "failed_check",
        "elapsed_s",
        "count",
        "release_id",
        "host",
        "conn",
        "error_type",
        "outcome",
        "finish_reason",
        "tokens_in",
        "tokens_cached",
        "tokens_out",
        "duration_ms",
        "ttft_ms",
        "source",
        "in_seq",
        "child",
        # Detected hardware (hardware_detected, hardware_env_ignored): counts and names only.
        "gpus",
        "gpu_model",
        "nvswitches",
        "proof",
        "boot_record",
        "values",
        "gpu_devices",
    }
)

_secrets: set[str] = set()
_MAX_FALLBACK = 200


def register_secret(value: str) -> None:
    """Make the formatter redact `value` wherever it shows up (defence in depth)."""
    if value and len(value) >= 6:
        _secrets.add(value)


def _scrub(text: str) -> str:
    for s in _secrets:
        text = text.replace(s, "***")
    return text


def event_extra(event: str, **fields: Any) -> dict[str, Any]:
    """The `extra` of a structured event, for a direct `log.<level>(event, exc_info=True, ...)`
    in an `except` block (so the lint sees the exception is logged)."""
    kept = {k: v for k, v in fields.items() if k in ALLOWED_FIELDS}
    return {"trishool_event": event, "trishool_fields": kept}


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields: Any) -> None:
    """Log `event` with only whitelisted fields; everything else is dropped."""
    logger.log(level, event, extra=event_extra(event, **fields))


_STACK_FRAMES = 12


def _stack(tb: Any) -> list[str]:
    frames = traceback.extract_tb(tb)[-_STACK_FRAMES:]
    return [f"{frame.filename.rsplit('/', 1)[-1]}:{frame.lineno} {frame.name}" for frame in frames]


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "trishool_event", None)
        fields = getattr(record, "trishool_fields", None) or {}
        if event is None:
            event = record.getMessage()[:_MAX_FALLBACK]
            fields = {}
        out: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "event": event,
        }
        out.update({k: v for k, v in fields.items() if k in ALLOWED_FIELDS})
        if record.exc_info and record.exc_info[0] is not None:
            out["error_type"] = record.exc_info[0].__name__  # never the message
            out["stack"] = _stack(record.exc_info[2])  # code locations only
        return _scrub(json.dumps(out, default=str))


def configure_logging(level: int = logging.INFO, stream: Any = None) -> None:
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for name in ("websockets", "asyncssh", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
