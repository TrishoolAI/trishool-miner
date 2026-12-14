"""Training pass-through (box_protocol_v1.md "Training access", "Training flow control"): each
training session is one TCP connection to the training container's sshd. The sealed SSH bytes pass
both ways unread; the agent never opens them. Box-to-platform bytes move only within the session's
credit (training_rev 3), so a slow laptop slows the sshd instead of filling the hub's buffer."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable

from trishool_miner.agent.interfaces import LineDownError
from trishool_miner.agent.logs import log_event
from trishool_miner.agent.ssh.config import SendFn
from trishool_miner.protocol.signing import to_text
from trishool_miner.protocol.training import WINDOW_INITIAL

log = logging.getLogger(__name__)

ConnectFn = Callable[[], Awaitable[tuple[asyncio.StreamReader, asyncio.StreamWriter]]]
CHUNK = 16384
CONNECT_TIMEOUT_S = 5.0
MAX_SESSIONS = 8  # training design §5.4: editors use 1-2 per window


class _Session:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader = reader
        self.writer = writer
        self.credit = WINDOW_INITIAL
        self.credit_came = asyncio.Event()
        self.waiting = False
        self.task: asyncio.Task[None] | None = None


def tcp_connect(address: str) -> ConnectFn:
    """Connect to `host:port` (the training sshd's address in the compose)."""
    host, _, port = address.rpartition(":")
    return lambda: asyncio.open_connection(host, int(port))


class TrainingPipe:
    def __init__(self, send: SendFn, connect: ConnectFn, *, windowed: bool) -> None:
        self._send = send
        self._connect = connect
        self._windowed = windowed
        self._sessions: dict[str, _Session] = {}

    @staticmethod
    def may_send(credit: int, want: int) -> int:
        """How many of `want` ready bytes the box may send with `credit` left."""
        return max(0, min(credit, want))

    def session_ids(self) -> list[str]:
        return list(self._sessions)

    def has(self, session_id: str) -> bool:
        return session_id in self._sessions

    def local_port(self, session_id: str) -> int | None:
        session = self._sessions.get(session_id)
        return session.writer.get_extra_info("sockname")[1] if session else None

    def is_waiting_for_credit(self, session_id: str) -> bool:
        session = self._sessions.get(session_id)
        return session is not None and session.waiting

    async def open(self, session_id: str) -> None:
        if session_id in self._sessions:
            return
        if len(self._sessions) >= MAX_SESSIONS:
            await self._tell_closed(session_id, "too_many_sessions")
            return
        try:
            async with asyncio.timeout(CONNECT_TIMEOUT_S):
                reader, writer = await self._connect()
        except (OSError, TimeoutError):
            log_event(log, "training_sshd_unreachable", session=session_id)
            await self._tell_closed(session_id, "training_unavailable")
            return
        session = _Session(reader, writer)
        self._sessions[session_id] = session
        session.task = asyncio.create_task(self._pump(session_id, session))
        log_event(log, "training_session_open", session=session_id)

    async def on_data(self, session_id: str, data: bytes) -> None:
        session = self._sessions.get(session_id)
        if session is None:
            return
        try:
            session.writer.write(data)
            await session.writer.drain()
        except (ConnectionError, OSError):
            await self.close(session_id, "closed")

    def on_window(self, session_id: str, nbytes: int) -> None:
        session = self._sessions.get(session_id)
        if session is None:
            return
        session.credit += nbytes
        session.credit_came.set()

    async def on_close(self, session_id: str, reason: str) -> None:
        await self._end(session_id, reason, tell_platform=False)

    async def close(self, session_id: str, reason: str) -> None:
        """The box ends a session: the sshd and the platform both hear of it."""
        await self._end(session_id, reason, tell_platform=True)

    async def close_all(self, reason: str) -> None:
        for session_id in list(self._sessions):
            await self._end(session_id, reason, tell_platform=False)

    async def _pump(self, session_id: str, session: _Session) -> None:
        """sshd → platform, within the credit when windowed."""
        while True:
            size = CHUNK
            if self._windowed:
                while session.credit <= 0:
                    session.waiting = True
                    session.credit_came.clear()
                    await session.credit_came.wait()
                session.waiting = False
                size = self.may_send(session.credit, CHUNK)
            try:
                data = await session.reader.read(size)
            except (ConnectionError, OSError):
                data = b""
            if not data:
                break
            session.credit -= len(data)
            try:
                await self._send("ssh_data", {"session_id": session_id, "data": to_text(data)})
            except LineDownError:
                await self._drop(session_id, session, "line_down", tell_platform=False)
                return
        await self._drop(session_id, session, "closed", tell_platform=True)

    async def _drop(
        self, session_id: str, session: _Session, reason: str, *, tell_platform: bool
    ) -> None:
        """The pump's own end: the session goes unless something else already ended it."""
        if self._sessions.get(session_id) is not session:
            return
        del self._sessions[session_id]
        await self._shut(session_id, session, reason)
        if tell_platform:
            await self._tell_closed(session_id, reason)

    async def _end(self, session_id: str, reason: str, *, tell_platform: bool) -> None:
        session = self._sessions.pop(session_id, None)
        if session is None:
            return
        if session.task is not None and session.task is not asyncio.current_task():
            session.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await session.task
        await self._shut(session_id, session, reason)
        if tell_platform:
            await self._tell_closed(session_id, reason)

    async def _shut(self, session_id: str, session: _Session, reason: str) -> None:
        session.writer.close()
        with contextlib.suppress(ConnectionError, OSError):
            await session.writer.wait_closed()
        log_event(log, "training_session_closed", session=session_id, reason=reason)

    async def _tell_closed(self, session_id: str, reason: str) -> None:
        # With the line down the platform already counts every session closed.
        with contextlib.suppress(LineDownError):
            await self._send("ssh_close", {"session_id": session_id, "reason": reason})
