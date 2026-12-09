"""The engine's lifecycle error: a short code, and for a start-up crash its checked reason."""

from __future__ import annotations

from typing import Any


class EngineError(Exception):
    """Engine lifecycle failure. `code` is a short machine code, never free text. `crash`: a
    start-up crash's report (crash_reason.clean'ed: codes and numbers only), else None."""

    def __init__(self, code: str, crash: dict[str, Any] | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.crash = crash
