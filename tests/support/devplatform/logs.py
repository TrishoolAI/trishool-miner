"""Metadata-only JSON-lines logging: message bodies never reach it; fields are whitelisted."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

ALLOWED_FIELDS = frozenset(
    {
        "server_id",
        "request_id",
        "session_id",
        "state",
        "from",
        "to",
        "reason",
        "code",
        "failed_check",
        "failed_step",
        "type",
        "purpose",
        "release_id",
        "attestation_id",
        "outcome",
        "ok",
        "chunks",
        "tokens_in",
        "tokens_out",
        "port",
        "path",
        "count",
        "status",
        "peer",
        "error_type",
        "final",
        "part",
    }
)
log = logging.getLogger("devplatform")


class _Fmt(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        fields = getattr(record, "dp_fields", {})
        out: dict[str, Any] = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "event": getattr(record, "dp_event", record.name),
        }
        out.update({k: v for k, v in fields.items() if k in ALLOWED_FIELDS})
        return json.dumps(out, default=str)


def configure(log_file: Path | None = None, stream: Any = sys.stderr) -> list[logging.Handler]:
    """Install handlers on the devplatform logger; returns them so a caller can remove them."""
    handlers: list[logging.Handler] = []
    if stream is not None:
        handlers.append(logging.StreamHandler(stream))
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    for h in handlers:
        h.setFormatter(_Fmt())
        log.addHandler(h)
    log.setLevel(logging.INFO)
    log.propagate = False
    return handlers


def event(name: str, level: int = logging.INFO, **fields: Any) -> None:
    log.log(level, name, extra={"dp_event": name, "dp_fields": fields})
