from __future__ import annotations


class EngineError(Exception):
    """Engine lifecycle failure. `code` is a short machine code, never free text."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code
