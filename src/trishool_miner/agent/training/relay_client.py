"""The agent's side of the training relay (`trishool.training.relay.v1`, see training/relay.py).

The relay runs in the training container, which belongs to the training user: every byte it sends
is untrusted. Lengths are bounded, unknown frame kinds end the session, and nothing the agent knows
(keys, environment, files) is ever sent: only the terminal type, its size and the command.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import struct
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

FRAME_MAX = 65536
CONNECT_TIMEOUT_S = 10.0


class RelayError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def parse_address(address: str) -> tuple[str, int]:
    host, sep, port = address.rpartition(":")
    if not sep or not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise RelayError("training_relay_address_invalid")
    return host, int(port)


def frame(kind: bytes, payload: bytes = b"") -> bytes:
    return kind + struct.pack(">I", len(payload)) + payload


async def read_frame(reader: asyncio.StreamReader) -> tuple[bytes, bytes]:
    head = await reader.readexactly(5)
    size = struct.unpack(">I", head[1:])[0]
    if size > FRAME_MAX:
        raise RelayError("training_relay_frame_too_large")
    return head[:1], await reader.readexactly(size)


def header(term: str | None, rows: int, cols: int, command: str | None) -> bytes:
    body = {"v": 1, "term": term, "rows": rows or 24, "cols": cols or 80, "command": command}
    return json.dumps(body, separators=(",", ":")).encode() + b"\n"


@dataclass
class RelaySession:
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter

    async def send_stdin(self, data: bytes) -> None:
        for start in range(0, len(data), FRAME_MAX):
            self.writer.write(frame(b"d", data[start : start + FRAME_MAX]))
        await self.writer.drain()

    async def resize(self, rows: int, cols: int) -> None:
        self.writer.write(frame(b"w", struct.pack(">HH", rows & 0xFFFF, cols & 0xFFFF)))
        await self.writer.drain()

    async def end_stdin(self) -> None:
        self.writer.write(frame(b"c"))
        await self.writer.drain()

    async def pump(
        self,
        on_stdout: Callable[[bytes], Awaitable[None]],
        on_stderr: Callable[[bytes], Awaitable[None]],
    ) -> int:
        """Forward output until the relay reports the exit status; a cut line is status 255."""
        try:
            while True:
                kind, payload = await read_frame(self.reader)
                if kind == b"d":
                    await on_stdout(payload)
                elif kind == b"e":
                    await on_stderr(payload)
                elif kind == b"x" and len(payload) == 4:
                    status: int = struct.unpack(">i", payload)[0]
                    return status if 0 <= status < 256 else 255
                else:
                    raise RelayError("training_relay_bad_frame")
        except (asyncio.IncompleteReadError, ConnectionError):
            return 255

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.writer.close()


async def open_session(
    address: str, term: str | None, rows: int, cols: int, command: str | None
) -> RelaySession:
    host, port = parse_address(address)
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), CONNECT_TIMEOUT_S
        )
    except (OSError, TimeoutError) as exc:
        raise RelayError("training_relay_unreachable") from exc
    writer.write(header(term, rows, cols, command))
    await writer.drain()
    return RelaySession(reader, writer)


async def run_command(address: str, command: str, timeout_s: float) -> tuple[int, bytes, bytes]:
    """Run one command in the training container (no terminal); tests and checks only."""
    session = await open_session(address, None, 24, 80, command)
    out: list[bytes] = []
    err: list[bytes] = []

    async def keep_out(data: bytes) -> None:
        out.append(data)

    async def keep_err(data: bytes) -> None:
        err.append(data)

    try:
        await session.end_stdin()
        status = await asyncio.wait_for(session.pump(keep_out, keep_err), timeout_s)
    finally:
        session.close()
    return status, b"".join(out), b"".join(err)
