"""A stand-in for the hub's SSH door, for the training tests: it accepts any laptop key and turns
each `direct-tcpip` channel to the box's name into a training session on the agent's pipe, the way
the hub turns it into ssh_open/ssh_data/ssh_close over the line. Like the hub, it grants the box
credit (ssh_window) only as the laptop takes the bytes, and records the most it ever held."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
from typing import Any

import asyncssh

from trishool_miner.agent.ssh.training_pipe import TrainingPipe, tcp_connect
from trishool_miner.protocol import signing

HUB_BUFFER_CAP = 8 << 20


class _Channel(asyncssh.SSHTCPSession[bytes]):
    def __init__(self, door: Door, session_id: str) -> None:
        self.door = door
        self.id = session_id
        self.chan: asyncssh.SSHTCPChannel[bytes] | None = None
        self.inbox: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.ungranted = 0
        self.paused = False
        self.worker: asyncio.Task[None] | None = None

    def connection_made(self, chan: asyncssh.SSHTCPChannel[bytes]) -> None:  # type: ignore[override]
        self.chan = chan
        self.worker = asyncio.create_task(self._feed())

    async def _feed(self) -> None:
        """The laptop's bytes to the box, in order, as the line carries them."""
        await self.door.pipe.open(self.id)
        while (data := await self.inbox.get()) is not None:
            await self.door.pipe.on_data(self.id, data)
        await self.door.pipe.on_close(self.id, "client_closed")

    def data_received(self, data: bytes, datatype: Any) -> None:
        self.inbox.put_nowait(data)

    def eof_received(self) -> bool:
        self.inbox.put_nowait(None)
        return False

    def connection_lost(self, exc: Exception | None) -> None:
        self.inbox.put_nowait(None)

    def pause_writing(self) -> None:
        self.paused = True

    def resume_writing(self) -> None:
        self.paused = False
        self._grant()

    def to_laptop(self, data: bytes) -> None:
        assert self.chan is not None
        self.chan.write(data)
        self.ungranted += len(data)
        self.door.most_held = max(self.door.most_held, self.chan.get_write_buffer_size())
        if not self.paused:
            self._grant()

    def _grant(self) -> None:
        if self.ungranted:
            self.door.pipe.on_window(self.id, self.ungranted)
            self.ungranted = 0


class _Server(asyncssh.SSHServer):
    def __init__(self, door: Door) -> None:
        self.door = door

    def begin_auth(self, username: str) -> bool:
        return True

    def public_key_auth_supported(self) -> bool:
        return True

    def validate_public_key(self, username: str, key: asyncssh.SSHKey) -> bool:
        return True

    def connection_requested(
        self, dest_host: str, dest_port: int, orig_host: str, orig_port: int
    ) -> Any:
        if dest_host != self.door.box_name:
            return False
        channel = _Channel(self.door, f"s{next(self.door.ids)}")
        self.door.channels[channel.id] = channel
        return channel


class Door:
    def __init__(self, box_name: str, training_sshd: str) -> None:
        self.box_name = box_name
        self.pipe = TrainingPipe(self._from_box, tcp_connect(training_sshd), windowed=True)
        self.channels: dict[str, _Channel] = {}
        self.ids = itertools.count(1)
        self.most_held = 0
        self.closes: list[dict[str, Any]] = []
        self._server: asyncssh.SSHAcceptor | None = None

    async def start(self) -> int:
        self._server = await asyncssh.create_server(
            lambda: _Server(self),
            "127.0.0.1",
            0,
            server_host_keys=[asyncssh.generate_private_key("ssh-ed25519")],
        )
        return self._server.sockets[0].getsockname()[1]  # type: ignore[no-any-return]

    async def stop(self) -> None:
        await self.pipe.close_all("line_down")
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _from_box(self, type: str, body: dict[str, Any]) -> None:
        channel = self.channels.get(body["session_id"])
        if type == "ssh_data" and channel is not None:
            channel.to_laptop(signing.from_text(body["data"]))
        elif type == "ssh_close":
            self.closes.append(body)
            if channel is not None and channel.chan is not None:
                with contextlib.suppress(OSError):
                    channel.chan.close()
