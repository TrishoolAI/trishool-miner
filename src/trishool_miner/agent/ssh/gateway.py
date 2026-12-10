"""SshGateway: multiplexes engineer SSH sessions over ssh_open/ssh_data/ssh_close line messages."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
import time
from collections.abc import Awaitable, Callable

import asyncssh

from trishool_miner.agent.ssh.config import SendFn, SshConfig
from trishool_miner.agent.ssh.recording import Recorder
from trishool_miner.agent.ssh.server import (
    ConnState,
    generate_host_key,
    server_options,
)
from trishool_miner.protocol.signing import to_text

log = logging.getLogger("trishool_miner.agent.ssh.gateway")

_CHUNK = 16384


class _Session:
    def __init__(self, gw: SshGateway, session_id: str) -> None:
        self.gw = gw
        self.id = session_id
        self.recorder = Recorder(
            session_id,
            gw._send,
            {"host_key_fingerprint": gw.host_key_fingerprint},
            gw.config.recording_flush_bytes,
            gw.config.recording_flush_interval_s,
        )
        self.last_activity = time.monotonic()
        self.total_bytes = 0
        self.done = False
        self.conn: asyncssh.SSHServerConnection | None = None
        self.state: ConnState | None = None
        self.sock_app: socket.socket | None = None
        self.sock_ssh: socket.socket | None = None
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self.tasks: list[asyncio.Task[None]] = []
        self.serve_task: asyncio.Task[None] | None = None

    def touch(self, nbytes: int = 0) -> None:
        self.last_activity = time.monotonic()
        self.total_bytes += nbytes

    async def start(self) -> None:
        cfg = self.gw.config
        a, b = socket.socketpair()
        self.sock_ssh, self.sock_app = a, b
        a.setblocking(False)
        b.setblocking(False)
        self.state = ConnState(
            config=cfg,
            recorder=self.recorder,
            ca_keys=self.gw._ca_keys,
            session_id=self.id,
            host_key_fingerprint=self.gw.host_key_fingerprint,
            on_activity=self.touch,
            training_relay=self.gw._training_relay,
            on_training=self.gw._training_count_changed,
        )
        self.reader, self.writer = await asyncio.open_connection(sock=b)
        self.recorder.start()
        self.serve_task = asyncio.create_task(self._serve(a))
        self.tasks = [
            asyncio.create_task(self._pump_out()),
            asyncio.create_task(self._idle_watch()),
        ]

    async def _serve(self, sock: socket.socket) -> None:
        # run_server only returns once authentication has completed (or failed)
        assert self.state is not None  # noqa: S101
        try:
            self.conn = await asyncssh.run_server(
                sock, **server_options(self.gw.config, self.gw._host_key, self.state)
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            log.info("ssh auth did not complete session=%s", self.id, exc_info=True)
            await self.gw._finish(self, "auth_failed", notify=True)

    async def _pump_out(self) -> None:
        assert self.reader is not None  # noqa: S101
        try:
            while True:
                data = await self.reader.read(_CHUNK)
                if not data:
                    break
                self.touch(len(data))
                await self.gw._send("ssh_data", {"session_id": self.id, "data": to_text(data)})
                if self._over_limit():
                    await self.gw._finish(self, "max_bytes", notify=True)
                    return
        except (ConnectionError, OSError):
            pass
        await self.gw._finish(self, "session_ended", notify=True)

    def _over_limit(self) -> bool:
        limit = self.gw.config.max_session_bytes
        return limit is not None and self.total_bytes > limit

    async def _idle_watch(self) -> None:
        idle = self.gw.config.idle_timeout_s
        tick = max(0.05, min(idle / 4, 5.0))
        while True:
            await asyncio.sleep(tick)
            if time.monotonic() - self.last_activity >= idle:
                await self.gw._finish(self, "idle_timeout", notify=True)
                return

    async def feed(self, data: bytes) -> None:
        assert self.writer is not None  # noqa: S101
        self.touch(len(data))
        if self._over_limit():
            await self.gw._finish(self, "max_bytes", notify=True)
            return
        try:
            self.writer.write(data)
            await self.writer.drain()
        except (ConnectionError, OSError):
            await self.gw._finish(self, "session_ended", notify=True)

    async def teardown(self) -> None:
        """Stop everything; flush the final recording. Safe to call from any task."""
        me = asyncio.current_task()
        st = self.state
        if st is not None:
            st.kill_all()
            if st.conn is not None:
                st.conn.abort()
        for s in (self.sock_app, self.sock_ssh):
            if s is not None:
                with contextlib.suppress(OSError):
                    s.close()
        if st is not None and st.connected:
            # let asyncssh run connection_lost (records the auth_failed marker if applicable)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(st.lost.wait(), timeout=2)
        for t in [*self.tasks, self.serve_task]:
            if t is not None and t is not me:
                t.cancel()
        for t in [*self.tasks, self.serve_task]:
            if t is not None and t is not me:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t
        if self.writer is not None:
            with contextlib.suppress(Exception):
                self.writer.close()
        await self.recorder.finish()


class SshGateway:
    def __init__(self, config: SshConfig, send: SendFn) -> None:
        self.config = config
        self._send = send
        # asyncssh logs commands (INFO) and packet contents (DEBUG2): keep it quiet.
        logging.getLogger("asyncssh").setLevel(logging.WARNING)
        self._host_key = generate_host_key()
        self._ca_keys = [asyncssh.import_public_key(k) for k in config.ca_public_keys]
        self.host_key_fingerprint: str = self._host_key.get_fingerprint("sha256")
        self.host_public_key: str = self._host_key.export_public_key("openssh").decode().strip()
        self._sessions: dict[str, _Session] = {}
        # Training (design §4a): the relay while access is open; the job hears the count.
        self._training_relay: str | None = None
        self.on_training_sessions: Callable[[int], Awaitable[None]] | None = None
        self._count_tasks: set[asyncio.Task[None]] = set()
        # validate config early (raises ValueError on bad CA list)
        from trishool_miner.agent.ssh.server import authorized_keys_text

        authorized_keys_text(config)

    @property
    def active_sessions(self) -> int:
        return len(self._sessions)

    async def on_open(self, session_id: str) -> None:
        if session_id in self._sessions:
            log.warning("ssh_open duplicate session=%s ignored", session_id)
            return
        if len(self._sessions) >= self.config.max_sessions:
            log.info("ssh_open refused session=%s reason=too_many_sessions", session_id)
            await self._send("ssh_close", {"session_id": session_id, "reason": "too_many_sessions"})
            return
        sess = _Session(self, session_id)
        self._sessions[session_id] = sess
        log.info("ssh_open session=%s", session_id)
        try:
            await sess.start()
        except Exception:
            log.exception("ssh session start failed session=%s", session_id)
            await self._finish(sess, "internal_error", notify=True)

    async def on_data(self, session_id: str, data: bytes) -> None:
        sess = self._sessions.get(session_id)
        if sess is None or sess.done:
            log.info("ssh_data for unknown session=%s ignored", session_id)
            return
        await sess.feed(data)

    async def on_close(self, session_id: str, reason: str | None) -> None:
        sess = self._sessions.get(session_id)
        if sess is None:
            log.info("ssh_close for unknown session=%s ignored", session_id)
            return
        log.info("ssh_close from platform session=%s reason=%s", session_id, reason)
        await self._finish(sess, reason or "platform_close", notify=False)

    async def open_training(self, relay: str) -> None:
        """Let `trishool-train` certificates in from now on, each into the training container."""
        self._training_relay = relay
        log.info("training access open")

    async def close_training(self, reason: str) -> None:
        """Refuse new training sessions and end every open one (engineers' sessions stay)."""
        self._training_relay = None
        for sess in list(self._sessions.values()):
            if sess.state is not None and sess.state.is_training:
                await self._finish(sess, reason, notify=True)
        log.info("training access closed reason=%s", reason)

    def training_sessions(self) -> int:
        return sum(
            1 for s in self._sessions.values() if s.state is not None and s.state.is_training
        )

    def _training_count_changed(self) -> None:
        if self.on_training_sessions is None:
            return
        task = asyncio.get_running_loop().create_task(
            self.on_training_sessions(self.training_sessions())
        )
        self._count_tasks.add(task)
        task.add_done_callback(self._count_tasks.discard)

    async def close_all(self, reason: str) -> None:
        for sess in list(self._sessions.values()):
            await self._finish(sess, reason, notify=False)

    async def _finish(self, sess: _Session, reason: str, notify: bool) -> None:
        if sess.done:
            return
        sess.done = True
        self._sessions.pop(sess.id, None)
        if sess.state is not None and sess.state.is_training:
            self._training_count_changed()
        log.info("ssh session end session=%s reason=%s", sess.id, reason)
        await sess.teardown()
        if notify:
            try:
                await self._send("ssh_close", {"session_id": sess.id, "reason": reason})
            except Exception:
                log.warning("ssh_close send failed session=%s", sess.id, exc_info=True)
