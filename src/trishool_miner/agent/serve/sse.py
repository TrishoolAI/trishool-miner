"""Minimal Server-Sent-Events parser (data fields only)."""

from __future__ import annotations

from collections.abc import AsyncIterator

DONE = "[DONE]"


async def iter_sse(lines: AsyncIterator[str]) -> AsyncIterator[str]:
    """Yield the data payload of each event. Multi-line `data:` fields are joined with \\n.

    The `[DONE]` sentinel is yielded as-is and ends the iteration.
    """
    data: list[str] = []
    async for line in lines:
        line = line.rstrip("\r")
        if line == "":
            if data:
                payload = "\n".join(data)
                data = []
                yield payload
                if payload == DONE:
                    return
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        if name != "data":
            continue
        data.append(value[1:] if value.startswith(" ") else value)
    if data:  # stream ended without the blank terminator line
        yield "\n".join(data)
