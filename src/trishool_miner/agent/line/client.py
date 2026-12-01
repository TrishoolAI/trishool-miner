"""LineClient: owns the dial-out WebSocket, the handshake and signed, ordered dispatch."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from collections.abc import Awaitable, Coroutine
from typing import Any, Protocol
from urllib.parse import urlparse

from pydantic import ValidationError
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from trishool_miner import __version__
from trishool_miner.agent.attest import AttestError, BindingContext, EvidenceCollector
from trishool_miner.agent.config import AgentConfig
from trishool_miner.agent.interfaces import LineDownError
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.line.backoff import Backoff
from trishool_miner.agent.line.heartbeat import HeartbeatSender
from trishool_miner.agent.line.watchdog import Watchdog
from trishool_miner.agent.logs import log_event
from trishool_miner.protocol.envelope import (
    EnvelopeRejectedError,
    EnvelopeVerifier,
    SeqCounter,
    sign_envelope,
)
from trishool_miner.protocol.keys import b64url_encode
from trishool_miner.protocol.messages import (
    BOX_TO_PLATFORM,
    PLATFORM_TO_BOX,
    Admitted,
    Body,
    Challenge,
    Hello,
    Refused,
    dump_body,
    parse_body,
)

log = logging.getLogger("trishool_miner.agent.line")

MAX_SKEW_MS = 300_000
# Platform message types acted on after admission ('challenge' only during the handshake).
DISPATCHED = frozenset(
    {
        "admitted",
        "refused",
        "load_model",
        "weights_key",
        "drain",
        "restart_engine",
        "recheck",
        "request",
        "ssh_open",
        "ssh_data",
        "ssh_close",
    }
)
_SSH_TYPES = frozenset({"ssh_open", "ssh_data", "ssh_close"})


class LineHandler(Protocol):
    def current_model_release_id(self) -> str | None: ...
    def heartbeat_snapshot(self) -> Awaitable[dict[str, Any]]: ...
    async def on_admitted(self, admitted: Admitted) -> None: ...
    async def handle(self, type: str, body: Body) -> None: ...
    async def on_line_down(self) -> None: ...


class _HandshakeFailedError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class LineClient:
    def __init__(
        self,
        config: AgentConfig,
        keys: BoxKeys,
        collector: EvidenceCollector,
        handler: LineHandler,
        watchdog: Watchdog,
        *,
        host_key: str | None = None,
        backoff: Backoff | None = None,
        gpu_health_fn: Any = None,
    ) -> None:
        self.config = config
        self._keys = keys
        self._collector = collector
        self._handler = handler
        self._watchdog = watchdog
        self._host_key = host_key
        self._gpu_health_fn = gpu_health_fn
        self.backoff = backoff or Backoff(
            config.backoff_base_s,
            config.backoff_cap_s,
            config.backoff_jitter,
            config.backup_after,
            main_url=config.line_url,
            backup_url=config.line_backup_url,
        )
        self._seq = SeqCounter()  # process-wide: keeps increasing across connections
        self._send_lock = asyncio.Lock()
        self._ws: ClientConnection | None = None
        self._conn: str | None = None
        self._control_key = config.control_key
        self._tasks: set[asyncio.Task[None]] = set()
        self._ssh_tail: dict[str, asyncio.Task[None]] = {}
        # identity learned from the platform (kept across reconnects within the process)
        self.server_id: str | None = None
        self.attestation_id: str | None = None
        self.hotkey: str | None = None
        self.miner_key_id: str | None = None
        self.connected = False  # admitted and line up
        self.current_conn_id: str | None = None
        self.connections = 0

    # ---- sending ----------------------------------------------------------------------------

    async def send(self, type: str, body: dict[str, Any]) -> None:
        if type not in BOX_TO_PLATFORM:
            raise ValueError(f"not a box message type: {type}")
        ws, conn = self._ws, self._conn
        if ws is None or conn is None:
            raise LineDownError("not connected")
        async with self._send_lock:
            env = sign_envelope(type, self._seq.next(), body, self._keys.session_private, conn=conn)
            try:
                await ws.send(json.dumps(env, separators=(",", ":")))
            except ConnectionClosed as exc:
                raise LineDownError("connection closed") from exc

    # ---- main loop --------------------------------------------------------------------------

    async def run(self) -> None:
        self._watchdog.mark_down()
        while True:
            url = self.backoff.next_url()
            admitted = False
            delay: float
            try:
                async with connect(
                    url,
                    max_size=self.config.max_message_bytes,
                    ping_interval=self.config.ping_interval_s,
                    open_timeout=self.config.open_timeout_s,
                ) as ws:
                    admitted = await self._connection(ws)
            except asyncio.CancelledError:
                raise
            except _HandshakeFailedError as exc:
                log_event(log, "handshake_failed", level=logging.WARNING, reason=exc.reason)
            except Exception as exc:
                log_event(
                    log,
                    "connect_failed",
                    level=logging.WARNING,
                    host=urlparse(url).hostname or "",
                    error_type=type(exc).__name__,
                )
            finally:
                await self._teardown(admitted)
            self._watchdog.mark_down()
            delay = self.backoff.dropped() if admitted else self.backoff.failure()
            log_event(log, "redial", delay_s=round(delay, 3), count=self.backoff.failures)
            await asyncio.sleep(delay)

    async def _teardown(self, admitted: bool) -> None:
        self._ws = None
        self._conn = None
        self.connected = False
        for t in list(self._tasks):
            t.cancel()
        for t in list(self._tasks):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        self._tasks.clear()
        self._ssh_tail.clear()
        if admitted:
            with contextlib.suppress(Exception):
                await self._handler.on_line_down()

    async def _connection(self, ws: ClientConnection) -> bool:
        """One connection: handshake then serve. Returns True if it was admitted."""
        conn = b64url_encode(os.urandom(16))
        self._ws, self._conn = ws, conn
        self.connections += 1
        verifier = EnvelopeVerifier(
            self._control_key, PLATFORM_TO_BOX, max_skew_ms=MAX_SKEW_MS, expected_conn=conn
        )
        await self._send_hello(conn)
        admitted = await self._handshake(ws, verifier)
        self.server_id = admitted.server_id
        self.attestation_id = admitted.attestation_id
        self.hotkey = admitted.hotkey
        self.miner_key_id = admitted.miner_key_id
        self.current_conn_id = conn
        self.connected = True
        self.backoff.reset()
        self._watchdog.mark_up()
        log_event(log, "admitted", server_id=admitted.server_id, state=admitted.state)
        hb = HeartbeatSender(
            self.send,
            self._handler.heartbeat_snapshot,
            self.config.heartbeat_s,
            self.config.gpu_every,
            self._gpu_health_fn,
        )
        hb_task = asyncio.create_task(hb.run())
        try:
            await self._handler.on_admitted(admitted)
            await self._receive_loop(ws, verifier)
        finally:
            hb_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await hb_task
        return True

    async def _send_hello(self, conn: str) -> None:
        c = self.config
        hello = Hello(
            miner_key=c.miner_key,
            box_release_id=c.box_release_id,
            patch_id=c.patch_id,
            declared_profile=c.declared_profile,
            session_pubkey=b64url_encode(self._keys.session_pubkey),
            kex_pubkey=b64url_encode(self._keys.kex_pubkey),
            agent_version=__version__,
            server_id_hint=self.server_id,
            conn_id=conn,
            host_key=self._host_key,
        )
        await self.send("hello", dump_body(hello))

    # ---- receiving --------------------------------------------------------------------------

    def _accept(self, raw: str | bytes, verifier: EnvelopeVerifier) -> tuple[str, Body] | None:
        """Verify + parse one frame. Anything not fully valid is dropped (None)."""
        try:
            env = verifier.verify(raw)
        except EnvelopeRejectedError as exc:
            log_event(log, "frame_dropped", level=logging.WARNING, reason=exc.reason)
            return None
        try:
            body = parse_body(env.type, env.body)
        except (KeyError, ValidationError):
            log_event(log, "frame_dropped", level=logging.WARNING, reason="bad_body", type=env.type)
            return None
        return env.type, body

    async def _next_message(
        self,
        ws: ClientConnection,
        verifier: EnvelopeVerifier,
        allowed: set[str],
        timeout: float,  # noqa: ASYNC109
    ) -> tuple[str, Body]:
        async def go() -> tuple[str, Body]:
            while True:
                raw = await ws.recv()
                msg = self._accept(raw, verifier)
                if msg is None:
                    continue
                if msg[0] not in allowed:
                    log_event(log, "frame_dropped", reason="unexpected_type", type=msg[0])
                    continue
                return msg

        try:
            return await asyncio.wait_for(go(), timeout)
        except TimeoutError as exc:
            raise _HandshakeFailedError("handshake_timeout") from exc

    async def _handshake(self, ws: ClientConnection, verifier: EnvelopeVerifier) -> Admitted:
        cfg = self.config
        _, body = await self._next_message(ws, verifier, {"challenge"}, cfg.handshake_timeout_s)
        assert isinstance(body, Challenge)  # noqa: S101
        if body.purpose != "admission":
            raise _HandshakeFailedError("bad_challenge_purpose")
        ctx = BindingContext(
            miner_key_id=self.miner_key_id or "",
            hotkey=self.hotkey or "",
            server_id=self.server_id,
            model_release_id=self._handler.current_model_release_id(),
        )
        try:
            evidence = await self._collector.collect(body, ctx)
        except AttestError as exc:
            raise _HandshakeFailedError(exc.code) from exc
        await self.send("evidence", dump_body(evidence))
        _, reply = await self._next_message(
            ws, verifier, {"admitted", "refused"}, cfg.admit_timeout_s
        )
        if isinstance(reply, Refused):
            log_event(log, "refused", failed_check=reply.failed_check)
            raise _HandshakeFailedError(f"refused:{reply.failed_check}")
        assert isinstance(reply, Admitted)  # noqa: S101
        return reply

    async def _receive_loop(self, ws: ClientConnection, verifier: EnvelopeVerifier) -> None:
        try:
            async for raw in ws:
                msg = self._accept(raw, verifier)
                if msg is None:
                    continue
                mtype, body = msg
                if mtype not in DISPATCHED:
                    log_event(log, "frame_dropped", reason="not_dispatched", type=mtype)
                    continue
                self._dispatch(mtype, body)
        except ConnectionClosed:
            log_event(log, "line_closed")

    # ---- dispatch ---------------------------------------------------------------------------

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _dispatch(self, mtype: str, body: Body) -> None:
        if mtype == "refused":
            log_event(log, "refused_midsession", type=mtype)
            return
        if mtype in _SSH_TYPES:
            sid: str = body.session_id  # type: ignore[attr-defined]
            prev = self._ssh_tail.get(sid)
            task = self._spawn(self._after(prev, mtype, body))
            self._ssh_tail[sid] = task
            if mtype == "ssh_close":
                task.add_done_callback(lambda t, s=sid: self._drop_tail(s, t))  # type: ignore[misc]
            return
        self._spawn(self._run_handler(mtype, body))

    def _drop_tail(self, sid: str, task: asyncio.Task[None]) -> None:
        if self._ssh_tail.get(sid) is task:
            del self._ssh_tail[sid]

    async def _after(self, prev: asyncio.Task[None] | None, mtype: str, body: Body) -> None:
        if prev is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await prev
        await self._run_handler(mtype, body)

    async def _run_handler(self, mtype: str, body: Body) -> None:
        try:
            if mtype == "admitted":
                assert isinstance(body, Admitted)  # noqa: S101
                self.server_id = body.server_id
                await self._handler.on_admitted(body)
            else:
                await self._handler.handle(mtype, body)
        except asyncio.CancelledError:
            raise
        except LineDownError:
            pass
        except Exception as exc:
            log_event(
                log, "handler_error", level=logging.ERROR, type=mtype, error_type=type(exc).__name__
            )
