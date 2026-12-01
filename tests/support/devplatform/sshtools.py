"""Engineer-side helpers: CA / user keys, certificate issuing, and the bastion SSH client.

The client opens a raw tunnel to the platform's localhost admin port (`POST /admin/ssh/<id>`); the
platform bridges it to `ssh_open`/`ssh_data` over the box's line. asyncssh runs on a local
socketpair that is pumped into that tunnel, so the SSH session is end-to-end with the box agent.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import asyncssh

_DUR = re.compile(r"(-?)(\d+(?:\.\d+)?)([smhd]?)")
_UNIT = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration(text: str) -> float:
    m = _DUR.fullmatch(text.strip())
    if not m:
        raise ValueError(f"bad duration {text!r} (use e.g. 90s, 30m, 2h, -1h)")
    value = float(m.group(2)) * _UNIT[m.group(3)]
    return -value if m.group(1) else value


def generate_keypair(out: Path, comment: str = "") -> str:
    """Write an ed25519 OpenSSH private key (0600) and `<out>.pub`; returns the public line."""
    key = asyncssh.generate_private_key("ssh-ed25519", comment=comment or None)
    out.write_bytes(key.export_private_key("openssh"))
    out.chmod(0o600)
    pub = key.export_public_key("openssh").decode().strip()
    Path(f"{out}.pub").write_text(pub + "\n")
    return pub


def issue_cert(
    ca_key: asyncssh.SSHKey,
    user_key: asyncssh.SSHKey,
    principal: str,
    valid_s: float,
    start_s: float = -60.0,
    key_id: str = "dev-engineer",
    serial: int | None = None,
) -> asyncssh.SSHCertificate:
    """User certificate valid from now+start_s until now+valid_s (negative = already expired)."""
    now = time.time()
    return ca_key.generate_user_certificate(
        user_key,
        key_id,
        serial=serial if serial is not None else int(now),
        principals=[principal],
        valid_after=now + start_s,
        valid_before=now + valid_s,
    )


def issue_cert_files(
    ca: Path,
    user_key: Path,
    principal: str,
    valid: str,
    start: str = "-1m",
    out: Path | None = None,
    key_id: str = "dev-engineer",
) -> Path:
    cert = issue_cert(
        asyncssh.read_private_key(ca),
        asyncssh.read_private_key(user_key),
        principal,
        parse_duration(valid),
        parse_duration(start),
        key_id,
    )
    target = out or Path(f"{user_key}-cert.pub")
    target.write_bytes(cert.export_certificate("openssh"))
    return target


@dataclass
class BastionSession:
    conn: asyncssh.SSHClientConnection
    session_id: str
    _tasks: list[asyncio.Task[None]]
    _tcp: asyncio.StreamWriter

    async def close(self) -> None:
        self.conn.close()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self.conn.wait_closed(), 3)
        for t in self._tasks:
            t.cancel()
        self._tcp.close()


async def open_tunnel(
    admin_url: str, server_id: str
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, dict[str, str]]:
    parts = urlsplit(admin_url)
    reader, writer = await asyncio.open_connection(parts.hostname, parts.port)
    request = (
        f"POST /admin/ssh/{server_id} HTTP/1.1\r\nHost: {parts.netloc}\r\nContent-Length: 0\r\n\r\n"
    )
    writer.write(request.encode())
    await writer.drain()
    head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").split("\r\n")
    status = int(head[0].split()[1])
    headers = {k.strip().lower(): v.strip() for k, _, v in (h.partition(":") for h in head[1:])}
    if status != 200:
        writer.close()
        raise ConnectionError(f"bastion refused (HTTP {status})")
    return reader, writer, headers


async def connect(
    admin_url: str,
    server_id: str,
    user_key: Path,
    cert: Path | None,
    username: str = "trishool-ops",
    **kwargs: Any,
) -> BastionSession:
    reader, writer, headers = await open_tunnel(admin_url, server_id)
    mine, theirs = socket.socketpair()
    mine.setblocking(False)
    theirs.setblocking(False)
    r2, w2 = await asyncio.open_connection(sock=theirs)

    async def pump(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
        try:
            while data := await src.read(16384):
                dst.write(data)
                await dst.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            with contextlib.suppress(Exception):
                dst.close()

    tasks = [asyncio.create_task(pump(reader, w2)), asyncio.create_task(pump(r2, writer))]
    key = asyncssh.read_private_key(user_key)
    keys: Any = [(key, asyncssh.read_certificate(cert))] if cert else [key]
    host_key = headers.get("x-host-key") or None
    known: Any = ([asyncssh.import_public_key(host_key)], [], []) if host_key else None
    try:
        conn = await asyncssh.connect(
            sock=mine,
            host="box",
            port=22,
            username=username,
            client_keys=keys,
            known_hosts=known,
            agent_path=None,
            **kwargs,
        )
    except BaseException:
        for t in tasks:
            t.cancel()
        writer.close()
        raise
    return BastionSession(conn, headers.get("x-session-id", ""), tasks, writer)


async def run_command(sess: BastionSession, cmd: str) -> tuple[str, int]:
    res = await sess.conn.run(cmd, check=False)
    out = res.stdout if isinstance(res.stdout, str) else (res.stdout or b"").decode()
    return out, res.exit_status if isinstance(res.exit_status, int) else 1


async def interactive(sess: BastionSession) -> int:
    """Interactive shell on the local terminal (raw mode), until the box closes the session."""
    import os
    import termios
    import tty

    loop = asyncio.get_running_loop()
    size = os.get_terminal_size() if sys.stdin.isatty() else os.terminal_size((80, 24))
    proc = await sess.conn.create_process(
        term_type=os.environ.get("TERM", "xterm"),
        term_size=(size.columns, size.lines),
        encoding=None,
    )
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd) if sys.stdin.isatty() else None
    if saved is not None:
        tty.setraw(fd)

    def on_stdin() -> None:
        data = os.read(fd, 4096)
        if data:
            proc.stdin.write(data)
        else:
            proc.stdin.write_eof()
            loop.remove_reader(fd)

    loop.add_reader(fd, on_stdin)
    try:
        while data := await proc.stdout.read(4096):
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
        await proc.wait_closed()
    finally:
        with contextlib.suppress(Exception):
            loop.remove_reader(fd)
        if saved is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
    return proc.exit_status if isinstance(proc.exit_status, int) else 0
