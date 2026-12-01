from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import sys
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import asyncssh
import pytest

from trishool_miner.agent.ssh import SshConfig, SshGateway
from trishool_miner.protocol.signing import from_text as b64url_decode
from trishool_miner.protocol.signing import to_text as b64url_encode


def _have_pty() -> bool:
    if sys.platform == "win32":
        return False
    try:
        import os
        import pty

        m, s = pty.openpty()
        os.close(m)
        os.close(s)
    except OSError:
        return False  # e.g. restricted sandbox
    return True


posix_only = pytest.mark.skipif(not _have_pty(), reason="needs /bin/sh and a working pty")


@dataclass
class Bastion:
    """Plays the platform bastion: records what the gateway sends, pumps bytes to clients."""

    sent: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    gateway: SshGateway | None = None
    _socks: dict[str, socket.socket] = field(default_factory=dict)
    _tasks: list[asyncio.Task[None]] = field(default_factory=list)

    async def send(self, mtype: str, body: dict[str, Any]) -> None:
        self.sent.append((mtype, body))
        if mtype == "ssh_data":
            sock = self._socks.get(body["session_id"])
            if sock is not None:
                with contextlib.suppress(OSError):
                    await asyncio.get_running_loop().sock_sendall(sock, b64url_decode(body["data"]))
        elif mtype == "ssh_close":
            sock = self._socks.get(body["session_id"])
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.close()

    async def _pump(self, sid: str, sock: socket.socket) -> None:
        assert self.gateway is not None
        loop = asyncio.get_running_loop()
        while True:
            try:
                data = await loop.sock_recv(sock, 65536)
            except OSError:
                data = b""
            if not data:  # the engineer's side hung up: the bastion tells the box
                await self.gateway.on_close(sid, "client_closed")
                return
            await self.gateway.on_data(sid, data)

    async def connect(self, sid: str, **kwargs: Any) -> asyncssh.SSHClientConnection:
        assert self.gateway is not None
        mine, theirs = socket.socketpair()
        mine.setblocking(False)
        theirs.setblocking(False)
        self._socks[sid] = theirs
        await self.gateway.on_open(sid)
        self._tasks.append(asyncio.create_task(self._pump(sid, theirs)))
        kwargs.setdefault("host", "box")
        kwargs.setdefault("port", 22)
        kwargs.setdefault("known_hosts", None)
        kwargs.setdefault("username", "eng")
        kwargs.setdefault("agent_path", None)
        return await asyncssh.connect(sock=mine, **kwargs)

    def recording(self, sid: str) -> tuple[dict[str, Any], list[list[Any]], bool]:
        parts = [b for t, b in self.sent if t == "ssh_recording" and b["session_id"] == sid]
        assert [p["part"] for p in parts] == list(range(len(parts)))
        text = b"".join(b64url_decode(p["data"]) for p in parts).decode()
        lines = [json.loads(line) for line in text.splitlines()]
        return lines[0], lines[1:], bool(parts and parts[-1]["final"])

    def has_final(self, sid: str) -> bool:
        return any(
            t == "ssh_recording" and b["session_id"] == sid and b["final"] for t, b in self.sent
        )

    def output_text(self, sid: str) -> str:
        _, events, _ = self.recording(sid)
        return "".join(e[2] for e in events if e[1] == "o")

    def closes(self) -> list[dict[str, Any]]:
        return [b for t, b in self.sent if t == "ssh_close"]

    async def wait_for(self, pred: Any, timeout: float = 10) -> None:  # noqa: ASYNC109
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return
            await asyncio.sleep(0.02)
        raise AssertionError("timeout waiting for condition")


@dataclass
class Pki:
    ca: asyncssh.SSHKey
    other_ca: asyncssh.SSHKey
    user: asyncssh.SSHKey

    @property
    def ca_pub(self) -> str:
        return self.ca.export_public_key("openssh").decode().strip()

    def cert(
        self,
        *,
        ca: asyncssh.SSHKey | None = None,
        principals: list[str] | None = None,
        valid_after: float | None = None,
        valid_before: float | None = None,
        key_id: str = "alice-req-1",
        serial: int = 42,
    ) -> asyncssh.SSHCertificate:
        now = time.time()
        return (ca or self.ca).generate_user_certificate(
            self.user,
            key_id,
            serial=serial,
            principals=["trishool-ops"] if principals is None else principals,
            valid_after=now - 60 if valid_after is None else valid_after,
            valid_before=now + 3600 if valid_before is None else valid_before,
        )


@pytest.fixture
def pki() -> Pki:
    return Pki(
        asyncssh.generate_private_key("ssh-ed25519"),
        asyncssh.generate_private_key("ssh-ed25519"),
        asyncssh.generate_private_key("ssh-ed25519"),
    )


@pytest.fixture
def make_bastion(pki: Pki) -> Any:
    created: list[Bastion] = []

    def make(**cfg: Any) -> Bastion:
        b = Bastion()
        cfg.setdefault("ca_public_keys", [pki.ca_pub])
        b.gateway = SshGateway(SshConfig(**cfg), b.send)
        created.append(b)
        return b

    yield make


@pytest.fixture
async def bastion(make_bastion: Any) -> AsyncIterator[Bastion]:
    b: Bastion = make_bastion(recording_flush_interval_s=0.2, home="/tmp")  # noqa: S108
    yield b
    assert b.gateway is not None
    await b.gateway.close_all("test_end")


__all__ = ["Bastion", "Pki", "b64url_encode", "posix_only"]
