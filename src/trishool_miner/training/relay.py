"""Training shell relay: runs INSIDE the training container (design §4a), standard library only.

The training container is a separate compose service: uid 20001, read-only root, no capabilities,
no-new-privileges, no data volume, no secrets, no Docker socket; only the GPUs and /scratch. The
agent never runs a training user's shell itself. For each training SSH session it opens one TCP
connection to this relay (on the internal training-ctl network, which only the agent and this
container join) and the relay starts the shell here, as this container's own user.

Nothing secret crosses this connection: the agent sends the terminal type, size and command only.
Everything inside this container is the training user's, so the agent treats every byte the relay
sends as untrusted (the client bounds every length).

Wire (`trishool.training.relay.v1`):
- agent → relay, first: one JSON line (≤ 4096 bytes) `{"v": 1, "term": str|null, "rows": int,
  "cols": int, "command": str|null}`.
- then frames both ways: 1 byte kind, 4 bytes big-endian length, payload (≤ 65536 bytes).
  agent → relay: `d` stdin, `w` window size (2 u16: rows, cols), `c` end of stdin.
  relay → agent: `d` stdout (and stderr with a terminal), `e` stderr (no terminal), `x` exit
  status (4 bytes, signed).
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import pty
import signal
import struct
import sys
import termios
from typing import Any

PORT = 7022
HEADER_MAX = 4096
FRAME_MAX = 65536
SCRATCH = "/scratch"
PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


def shell_argv(command: str | None) -> list[str]:
    shell = "/bin/bash" if os.path.exists("/bin/bash") else "/bin/sh"
    return [shell, "-c", command] if command else [shell, "-l"]


def shell_env(term: str | None) -> dict[str, str]:
    """A fresh environment: nothing is inherited from the container's own."""
    home = SCRATCH if os.access(SCRATCH, os.W_OK) else "/"
    tmp = os.path.join(home, ".tmp")
    with contextlib.suppress(OSError):
        os.makedirs(tmp, mode=0o700, exist_ok=True)
    return {
        "PATH": PATH,
        "HOME": home,
        "TMPDIR": tmp,
        "USER": "trainer",
        "LOGNAME": "trainer",
        "LANG": "C.UTF-8",
        "TERM": term or "xterm",
    }


def parse_header(line: bytes) -> dict[str, Any]:
    head = json.loads(line)
    if not isinstance(head, dict) or head.get("v") != 1:
        raise ValueError("bad header")
    term, command = head.get("term"), head.get("command")
    rows, cols = head.get("rows", 24), head.get("cols", 80)
    if term is not None and not isinstance(term, str):
        raise ValueError("bad term")
    if command is not None and not isinstance(command, str):
        raise ValueError("bad command")
    if not all(isinstance(v, int) and 0 < v < 65536 for v in (rows, cols)):
        raise ValueError("bad size")
    return {"term": term, "rows": rows, "cols": cols, "command": command}


def frame(kind: bytes, payload: bytes = b"") -> bytes:
    return kind + struct.pack(">I", len(payload)) + payload


async def read_frame(reader: asyncio.StreamReader) -> tuple[bytes, bytes]:
    head = await reader.readexactly(5)
    size = struct.unpack(">I", head[1:])[0]
    if size > FRAME_MAX:
        raise ValueError("frame too large")
    return head[:1], await reader.readexactly(size)


def _set_winsize(fd: int, rows: int, cols: int) -> None:
    with contextlib.suppress(OSError):
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


def _ctty() -> None:  # in the child, between fork and exec
    os.setsid()
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)


async def _session(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    loop = asyncio.get_running_loop()
    proc: asyncio.subprocess.Process | None = None
    master = -1
    try:
        head = parse_header(await reader.readuntil(b"\n"))
        argv, env = shell_argv(head["command"]), shell_env(head["term"])
        cwd = env["HOME"]
        if head["term"]:
            master, slave = pty.openpty()
            _set_winsize(slave, head["rows"], head["cols"])
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=slave,
                stdout=slave,
                stderr=slave,
                env=env,
                cwd=cwd,
                preexec_fn=_ctty,
            )
            os.close(slave)
            os.set_blocking(master, False)
            await _pump_pty(reader, writer, proc, master, loop)
        else:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=cwd,
                start_new_session=True,
            )
            await _pump_pipes(reader, writer, proc)
        rc = await proc.wait()
        writer.write(frame(b"x", struct.pack(">i", rc if rc >= 0 else 128 - rc)))
        await writer.drain()
    except (asyncio.IncompleteReadError, ConnectionError, ValueError, OSError):
        pass
    finally:
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
        if master >= 0:
            with contextlib.suppress(OSError):
                os.close(master)
        writer.close()


async def _pump_pty(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    proc: asyncio.subprocess.Process,
    master: int,
    loop: asyncio.AbstractEventLoop,
) -> None:
    done = asyncio.Event()

    def readable() -> None:
        try:
            data = os.read(master, FRAME_MAX)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        if not data:
            loop.remove_reader(master)
            done.set()
            return
        writer.write(frame(b"d", data))

    loop.add_reader(master, readable)

    async def feed() -> None:
        while True:
            kind, payload = await read_frame(reader)
            if kind == b"d":
                os.write(master, payload)
            elif kind == b"w" and len(payload) == 4:
                rows, cols = struct.unpack(">HH", payload)
                _set_winsize(master, rows, cols)
            elif kind == b"c":
                os.write(master, b"\x04")

    feeder = asyncio.create_task(feed())
    try:
        await asyncio.wait(
            [asyncio.create_task(done.wait()), feeder], return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        feeder.cancel()
        with contextlib.suppress(Exception):
            loop.remove_reader(master)
    await writer.drain()


async def _pump_pipes(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, proc: asyncio.subprocess.Process
) -> None:
    assert proc.stdin and proc.stdout and proc.stderr  # noqa: S101

    async def out(src: asyncio.StreamReader, kind: bytes) -> None:
        while data := await src.read(FRAME_MAX):
            writer.write(frame(kind, data))
            await writer.drain()

    async def feed() -> None:
        assert proc.stdin  # noqa: S101
        while True:
            kind, payload = await read_frame(reader)
            if kind == b"d":
                proc.stdin.write(payload)
                await proc.stdin.drain()
            elif kind == b"c":
                proc.stdin.close()

    feeder = asyncio.create_task(feed())
    try:
        await asyncio.gather(out(proc.stdout, b"d"), out(proc.stderr, b"e"))
    finally:
        feeder.cancel()


async def serve(host: str = "0.0.0.0", port: int = PORT) -> None:  # noqa: S104
    server = await asyncio.start_server(_session, host, port, limit=HEADER_MAX)
    async with server:
        await server.serve_forever()


def main() -> int:
    if os.getuid() == 0:
        print("training relay: refusing to run as root", file=sys.stderr)
        return 2
    asyncio.run(serve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
