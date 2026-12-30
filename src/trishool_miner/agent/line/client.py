"""LineClient: owns the dial-out WebSocket, the join (hello, challenge, evidence, admitted),
signed ordered dispatch and the reconnect loop. Spec: docs/box_protocol_v1.md."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable, Coroutine
from typing import Any, Protocol
from urllib.parse import urlparse

from pydantic import ValidationError
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from trishool_miner import __version__
from trishool_miner.agent.attest import AttestError, Collector
from trishool_miner.agent.config import AgentConfig
from trishool_miner.agent.health import MachineReader, NvmlReader
from trishool_miner.agent.interfaces import LineDownError, NotQuietError
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.line.backoff import Backoff
from trishool_miner.agent.line.heartbeat import HeartbeatSender, MetricReader, log_task_end
from trishool_miner.agent.line.watchdog import Watchdog
from trishool_miner.agent.logs import event_extra, log_event
from trishool_miner.agent.xid import XidWatcher
from trishool_miner.protocol import keyset, linecrypt, messages, signing
from trishool_miner.protocol.errors import ProtocolError
from trishool_miner.protocol.linecrypt import FLAG_COMPRESSED, LineCryptoError
from trishool_miner.protocol.objects import ARGS, Declared, Hardware, Shape
from trishool_miner.protocol.orders import OrderGuard
from trishool_miner.protocol.training import WINDOW_LEVEL

log = logging.getLogger("trishool_miner.agent.line")

REFUSED_CLOSE_CODES = frozenset({4401, 4403})
# Close 4401 refuses the key itself: final whatever the reason says.
KEY_REFUSED_CODE = 4401
# A refusal (`refused`, close 4403) stands the box down when redialling soon cannot change it:
# the key, miner or server is gone for good, or the box runs an image the platform does not
# accept. A stood-down box re-checks on its own, after 1, 2 and 5 minutes then every 15, in
# case the platform changed its mind; the watchdog is held meanwhile.
PERMANENT_REASONS = frozenset(
    {
        "bad_key",
        "unknown_key",
        "key_revoked",
        "banned",
        "unknown_miner",
        "server_revoked",
        "server_deleted",
        "server_superseded",
        "wrong_compose",
        "wrong_os_image",
        "wrong_key_provider",
        "wrong_release",
        "wrong_tee",
        "debug_td",
        "tcb_out_of_date",
    }
)
# The miner rotated or revoked the Miner Key this box started with. The key is read only at
# start and never becomes valid again, so the box neither redials nor re-checks: it logs one
# plain line and stays idle until restarted with a new key (it does not exit: its container
# restarts on exit and would only redial). A revoke can also arrive on a live line.
KEY_STOP_MESSAGES = {
    "miner_key_rotated": (
        "Miner Key was rotated: set the new key in TRISHOOL_MINER_KEY and restart"
    ),
    "miner_key_revoked": (
        "Miner Key revoked: claim a new key on the subnet site, set it in TRISHOOL_MINER_KEY "
        "and restart"
    ),
}
KEY_STOP_REASONS = frozenset(KEY_STOP_MESSAGES)
# Refusals that may clear are redialled with a fresh hello and challenge, same keys, waiting
# 30 s doubling to 15 minutes. Listed so each one is a decision; any code not in either set
# is treated the same way (never a tight loop, never a silent box).
RETRY_REASONS = frozenset(
    {
        # a checker or store on the platform's side was down or not ready
        "dstack_verifier_unavailable",
        "nras_unavailable",
        "chain_unavailable",
        "platform_unavailable",
        "hardware_check_not_configured",
        # the platform lost its state, or a proof check it can redo (its own trust data may
        # have been stale)
        "report_data_mismatch",
        "proof_required",
        "bad_evidence",
        "bad_nonce",
        "bad_result",
        "cpu_proof_invalid",
        "quote_not_attested",
        "gpu_proof_invalid",
        "gpu_proof_missing",
        "gpu_record_not_measured",
        "gpu_count_mismatch",
        "card_mismatch",
        "card_expired",
        "unknown_gpu",
        # the miner can fix it without touching the box (registering the hotkey again)
        "not_registered",
        # the server failed a load or a proof: the platform forgets the session, so the next
        # try is a fresh join
        "server_failed",
        # load and time limits, should one ever arrive as a refusal
        "busy",
        "hello_timeout",
        "evidence_timeout",
        "recheck_timeout",
    }
)


def refusal_is_permanent(reason: str, *, close_code: int | None) -> bool:
    """Whether a refusal stands the box down (True) or is redialled with back-off (False)."""
    return close_code == KEY_REFUSED_CODE or reason in PERMANENT_REASONS


GOING_AWAY = 1001
CLOSE_WAIT_S = 2.0
MIN_HEARTBEAT_S = 1
# Platform messages acted on once admitted ('challenge' only while joining).
DISPATCHED = frozenset(
    {
        "order",
        "request",
        "e2e_request",
        "cancel",
        "weights_key",
        "hf_ticket",
        "weights_urls",
        "grant_challenge",
        "grant_refused",
        "ssh_open",
        "ssh_data",
        "ssh_close",
        "attest",
        "training_keys",
        "training_host_cert",
    }
)
_SSH_TYPES = frozenset({"ssh_open", "ssh_data", "ssh_close"})
# Order results for an order that is refused before it runs.
REFUSED = "refused"
OK = "ok"
INTERNAL_ERROR = "internal_error"


class LineHandler(Protocol):
    def current_model_release_id(self) -> str | None: ...
    def in_flight(self) -> int: ...
    async def report_status(self, detail: dict[str, Any]) -> None: ...
    async def on_admitted(self) -> None: ...
    async def handle(self, type: str, body: dict[str, Any]) -> None: ...
    async def run_order(self, action: str, args: Shape, expires_at: int) -> str: ...
    async def on_line_down(self) -> None: ...


class _HandshakeFailedError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _RefusedError(Exception):
    """The platform refused this box (`refused`, close 4401 or 4403)."""

    def __init__(self, reason: str, close_code: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.close_code = close_code


class _LineClosedError(Exception):
    """The box closed the line after a bad encrypted frame."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


JOIN_TYPES = ("hello", "evidence")


class _Connection:
    """State of one connection: sequence numbers, and the line keys while it is encrypted."""

    def __init__(self, ws: ClientConnection) -> None:
        self.ws = ws
        self.out_seq = 0
        self.in_seq = 0
        self.line_key: str | None = None
        self.encrypted = False
        # Until `admitted` only the join goes out: the hub turns the line's crypto on as it
        # admits, so a plain frame sent in that gap would close the line 4400 bad_header.
        self.admitted = False
        self.compress_answers = True
        self.line_keys: linecrypt.LineKeys | None = None
        self.in_msg = 0
        self.out_msg = 0
        # Frames refused on this line (bad type, signature or sequence): reported in heartbeats,
        # so a platform numbering bug is never invisible (night9: a repeated seq hid one frame).
        self.frames_dropped = 0

    def forget_keys(self) -> None:
        if self.line_keys is not None:
            self.line_keys.forget()
            self.line_keys = None


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


class LineClient:
    def __init__(
        self,
        config: AgentConfig,
        keys: BoxKeys,
        collector: Collector,
        handler: LineHandler,
        watchdog: Watchdog,
        *,
        host_key: str | None = None,
        backoff: Backoff | None = None,
        gpu_health_fn: Any = None,
        clock_ms: Callable[[], int] = _now_ms,
    ) -> None:
        self.config = config
        self._keys = keys
        self._session_key = signing.to_text(keys.session_pubkey)
        self._collector = collector
        self._handler = handler
        self._watchdog = watchdog
        self._host_key = host_key
        self._gpu_health_fn = gpu_health_fn
        self._clock_ms = clock_ms
        self.backoff = backoff or Backoff(
            config.backoff_base_s,
            config.backoff_cap_s,
            config.backup_after,
            main_url=config.line_url,
            backup_url=config.line_backup_url,
            refused_first=config.refusal_backoff_s,
            refused_cap=config.refusal_backoff_cap_s,
            standdown_first=config.standdown_recheck_s,
            standdown_cap=config.standdown_recheck_cap_s,
        )
        self._orders = OrderGuard(config.control_pubkey, self._session_key)
        self._send_lock = asyncio.Lock()
        self._conn: _Connection | None = None
        self._heartbeat_s = 15
        self._hardware: list[Hardware] | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._ssh_tail: dict[str, asyncio.Task[None]] = {}
        # identity learned from the platform (kept across reconnects within the process)
        self.server_id: str | None = None
        self.attestation_id: str | None = None  # report_data (hex) of the admission evidence
        self.connected = False  # admitted and line up
        self.connections = 0
        self.stood_down: str | None = None  # the permanent refusal it is re-checking
        self.key_stopped: str | None = None  # the Miner Key refusal that stopped it for good
        self._closing = False

    # ---- sending ----------------------------------------------------------------------------

    async def send(self, type: str, body: dict[str, Any]) -> None:
        conn = self._conn
        if conn is None:
            raise LineDownError("not connected")
        if not conn.admitted and type not in JOIN_TYPES:
            raise LineDownError("not admitted")
        async with self._send_lock:
            conn.out_seq += 1
            message = signing.sign(
                self._keys.session_private,
                {"v": messages.VERSION, "type": type, "seq": conn.out_seq, "body": body},
            )
            raw = messages.encode(message)
            messages.parse(raw, sender="box")  # a frame we would not accept is a bug, never sent
            try:
                if conn.encrypted:
                    if conn.line_keys is None:
                        raise LineDownError("not connected")
                    compress = conn.compress_answers and type == "chunk"
                    conn.out_msg += 1
                    frame = linecrypt.seal(
                        conn.line_keys.box_to_hub(), conn.out_msg, raw, compress=compress
                    )
                    await conn.ws.send(frame)
                else:
                    await conn.ws.send(raw.decode())
            except ConnectionClosed as exc:
                raise LineDownError("connection closed") from exc

    async def close(self, reason: str) -> None:
        """Close the line on purpose (the box is stopping): code 1001 with the reason. `run`
        then returns instead of redialling."""
        self._closing = True
        conn = self._conn
        if conn is None:
            return
        log_event(log, "line_closing", reason=reason)
        with contextlib.suppress(TimeoutError, ConnectionClosed):
            await asyncio.wait_for(conn.ws.close(GOING_AWAY, reason), CLOSE_WAIT_S)

    # ---- main loop --------------------------------------------------------------------------

    async def run(self) -> None:
        self._watchdog.mark_down()
        # asked before the first dial: `hello` must reach the platform within 5 s
        self._hardware = await self._collector.hardware()
        while True:
            url = self.backoff.next_url()
            if self.stood_down is not None:
                log_event(log, "standdown_recheck", reason=self.stood_down)
            admitted = False
            refusal: str | None = None
            retry_after_s = 0.0
            final = False
            try:
                admitted, refusal, final = await self._dial(url)
            except asyncio.CancelledError:
                raise
            except _RefusedError as exc:
                refusal = exc.reason
                final = refusal_is_permanent(exc.reason, close_code=exc.close_code)
            except _HandshakeFailedError as exc:
                log_event(log, "handshake_failed", level=logging.WARNING, reason=exc.reason)
            except InvalidStatus as exc:
                retry_after_s = _retry_after_s(exc)
                log_event(
                    log,
                    "connect_refused",
                    level=logging.WARNING,
                    status=exc.response.status_code,
                    retry_after_s=retry_after_s,
                )
            except Exception:
                log.log(
                    logging.WARNING,
                    "connect_failed",
                    exc_info=True,
                    extra=event_extra("connect_failed", host=urlparse(url).hostname or ""),
                )
            finally:
                await self._teardown(admitted)
            self._watchdog.mark_down()
            if self._closing:
                return
            if refusal in KEY_STOP_REASONS:
                await self._stop_for_key(refusal)
                return
            if self.stood_down is not None and not (refusal is not None and final):
                self._end_stand_down()
            if refusal is not None and final:
                delay = self._stand_down(refusal)
            elif refusal is not None:
                delay = self.backoff.refused()
                log_event(
                    log,
                    "refused_redial",
                    level=logging.WARNING,
                    reason=refusal,
                    delay_s=round(delay, 3),
                    count=self.backoff.refusals,
                )
            elif admitted:
                delay = self.backoff.dropped()
            else:
                delay = self.backoff.failure(retry_after_s)
            log_event(log, "redial", delay_s=round(delay, 3), count=self.backoff.failures)
            await asyncio.sleep(delay)

    async def _dial(self, url: str) -> tuple[bool, str | None, bool]:
        """One connection. Returns (was admitted, reason the platform refused it if it did,
        whether that refusal is final)."""
        cfg = self.config
        async with connect(
            url,
            max_size=cfg.max_message_bytes,
            ping_interval=cfg.ping_interval_s,
            ping_timeout=cfg.ping_timeout_s,
            open_timeout=cfg.open_timeout_s,
        ) as ws:
            admitted = await self._connection(ws)
        if ws.close_code not in REFUSED_CLOSE_CODES:
            return admitted, None, False
        reason = ws.close_reason or str(ws.close_code)
        return admitted, reason, refusal_is_permanent(reason, close_code=ws.close_code)

    async def _stop_for_key(self, reason: str) -> None:
        """Stops dialling for good: one plain line, the watchdog held so it neither restarts nor
        reboots the box, then idle until the agent is stopped (SIGTERM cancels this wait)."""
        self.key_stopped = reason
        self._watchdog.hold(reason)
        log_event(log, "miner_key_stopped", level=logging.ERROR, reason=KEY_STOP_MESSAGES[reason])
        await asyncio.Event().wait()

    def _stand_down(self, reason: str) -> float:
        """A permanent refusal is not redialled soon: the reason has to change on the platform
        first. The box re-checks after 1, 2 and 5 minutes, then every 15 (jittered), with a normal
        join: key and miner refusals come before the challenge, so those re-checks cost the
        platform no proof check; image and server refusals are only known after one. The
        watchdog is held so it neither restarts nor reboots the box into a redial loop.
        Returns the wait before the re-check."""
        self.stood_down = reason
        self._watchdog.hold(reason)
        delay = self.backoff.stood_down()
        log_event(
            log,
            "stood_down",
            level=logging.ERROR,
            reason=reason,
            recheck_in_s=round(delay, 3),
            count=self.backoff.standdowns,
        )
        return delay

    def _end_stand_down(self) -> None:
        """A re-check ended without the permanent refusal (admitted, or some other failure)."""
        log_event(log, "stand_down_ended", reason=self.stood_down)
        self.stood_down = None
        self._watchdog.release()

    async def _teardown(self, admitted: bool) -> None:
        async with self._send_lock:
            conn = self._conn
            self._conn = None
            if conn is not None:
                conn.forget_keys()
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
        """One connection: join, then serve. Returns True if it was admitted."""
        conn = _Connection(ws)
        self._conn = conn
        self.connections += 1
        await self._send_hello()
        await self._join(conn)
        self.connected = True
        self.backoff.reset()
        self.stood_down = None
        self._watchdog.mark_up()
        log_event(log, "admitted", server_id=self.server_id)
        if getattr(self, "_health_readers", None) is None:
            # Once per agent: NVML handles and the CPU baseline survive reconnects.
            nvml = getattr(self._handler, "gpu_reader", None) or NvmlReader()
            self._health_readers = (nvml, MachineReader(str(self.config.data_dir)))
            # XIDs: one watcher thread for the agent's life, whatever the line does.
            self._xid = XidWatcher(control_dir=self.config.data_dir / "engine" / "control")
            self._xid.start()
        hb = HeartbeatSender(
            self.send,
            self._handler.in_flight,
            self._heartbeat_s,
            self.config.gpu_every,
            self._gpu_health_fn,
            self._handler.report_status,
            MetricReader(self.config.engine_url),
            nvml=self._health_readers[0],
            machine=self._health_readers[1],
            weights_root=getattr(self._handler, "current_weights_root", None),
            frames_dropped=lambda: conn.frames_dropped,
            xid=self._xid,
            engine_started_at=getattr(self._handler, "current_engine_started_at", None),
            settings_digest=getattr(self._handler, "current_settings_digest", None),
            feature_counts=getattr(self._handler, "feature_counts", None),
            disk_models=getattr(self._handler, "disk_models", None),
            step_report=getattr(self._handler, "step_report", None),
            gpu_fault_xid=getattr(self._handler, "gpu_fault_xid", None),
        )
        hb_task = asyncio.create_task(hb.run())
        hb_task.add_done_callback(log_task_end)
        try:
            await self._handler.on_admitted()
            await self._receive_loop(conn)
        finally:
            hb_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await hb_task
        return True

    def _gpu_fault_xid(self) -> int | None:
        """The handler's GPU fault for the join's `declared` (R17); None = it cannot tell."""
        at_join = getattr(self._handler, "join_gpu_fault_xid", None)
        return at_join() if at_join is not None else None

    def xid_watcher(self) -> XidWatcher | None:
        """The agent's XID watcher, once the first admission started it."""
        return getattr(self, "_xid", None)

    async def _send_hello(self) -> None:
        c = self.config
        declared = Declared(
            max_in_flight=c.max_in_flight,
            kex_key=signing.to_text(self._keys.kex_pubkey),
            e2e_key=self._keys.e2e_key,
            receipt_key=self._keys.receipt_key,
            host_key=self._host_key,
            hardware=self._hardware or [],
            patch_id=c.patch_id,
            agent_version=__version__,
            receipt_versions=[1, 2],
            box_state=messages.BOX_STATE_LEVEL,
            gpu_fault_xid=self._gpu_fault_xid(),
            switch_evidence=1,
            training=WINDOW_LEVEL if c.training_sshd else None,
            binding=2 if getattr(self._handler, "binds_engine", False) else None,
            customer_gpu=1 if _customer_gpu(self._handler) else None,
            served_aliases=1,
            served_name_update=1,
            time_limit=1,
            resume=1,
            reasoning_efforts=1,
        )
        declared_body = declared.model_dump(mode="json")
        if declared_body.get("host_key") is None:
            del declared_body["host_key"]
        if declared_body.get("receipt_versions") is None:
            del declared_body["receipt_versions"]
        if declared_body.get("gpu_fault_xid") is None:
            del declared_body["gpu_fault_xid"]
        if declared_body.get("training") is None:
            del declared_body["training"]
        await self.send(
            "hello",
            {
                "miner_key": c.miner_key,
                "release": c.box_release_id,
                "session_key": self._session_key,
                "declared": declared_body,
            },
        )

    # ---- joining ----------------------------------------------------------------------------

    async def _join(self, conn: _Connection) -> None:
        cfg = self.config
        challenge = await self._next(conn, {"challenge"}, cfg.handshake_timeout_s)
        evidence = await self._answer_challenge(challenge)
        await self.send("evidence", {"nonce": challenge["nonce"], "evidence": evidence})
        reply_type, reply = await self._next_typed(
            conn, {"admitted", "refused"}, cfg.admit_timeout_s
        )
        if reply_type == "refused":
            log_event(log, "refused", code=reply["code"])
            raise _RefusedError(reply["code"], 4403)
        self._accept_admitted(conn, reply, challenge["nonce"])
        # Named only once admitted: a refused join's proof is never kept, so receipts naming it
        # would fail every check (N51).
        if self.attestation_id is None:
            self.attestation_id = evidence["report_data"]
        self.server_id = reply["server_id"]
        self._heartbeat_s = max(reply["heartbeat_s"], MIN_HEARTBEAT_S)

    def _accept_admitted(self, conn: _Connection, reply: dict[str, Any], nonce: str) -> None:
        """Lock the line, or keep signed JSON when the dev flag allows `enc: none`."""
        if reply.get("nonce") != nonce:
            raise _HandshakeFailedError("nonce")
        enc = reply.get("enc", "aes-256-gcm")
        if enc == "none":
            if not self.config.allow_insecure:
                raise _HandshakeFailedError("insecure_line")
            if "line_key" not in reply:
                raise _HandshakeFailedError("bad_line_key")
            try:
                signing.load_public_key(reply["line_key"])
            except ProtocolError as exc:
                raise _HandshakeFailedError("bad_line_key") from exc
            conn.line_key = reply["line_key"]
            conn.encrypted = False
            conn.admitted = True
            return
        if enc != "aes-256-gcm":
            raise _HandshakeFailedError("bad_enc")
        if "line_kex" not in reply:
            raise _HandshakeFailedError("bad_kex")
        try:
            peer = signing.from_text(reply["line_kex"])
        except ProtocolError as exc:
            raise _HandshakeFailedError("bad_kex") from exc
        if len(peer) != 32:
            raise _HandshakeFailedError("bad_kex")
        try:
            shared = bytearray(self._keys.exchange(peer))
        except Exception as exc:
            raise _HandshakeFailedError("bad_kex") from exc
        try:
            if len(shared) != 32 or bytes(shared) == b"\x00" * 32:
                raise _HandshakeFailedError("bad_kex")
            conn.line_keys = linecrypt.derive_line_keys(bytes(shared), peer, self._keys.kex_pubkey)
        except LineCryptoError as exc:
            raise _HandshakeFailedError(exc.code) from exc
        finally:
            shared[:] = b"\x00" * len(shared)
        conn.encrypted = True
        conn.compress_answers = bool(reply.get("compress_answers", True))
        conn.line_key = None
        conn.admitted = True

    async def _answer_challenge(self, challenge: dict[str, Any]) -> dict[str, Any]:
        """The full evidence object for the challenge, on a first join and on every reconnect:
        the hub checks a returning box's evidence again once its newest proof is stale (a
        recheck that timed out, a long outage) and refuses one that sends none. A hub that
        doesn't need it ignores it. A multi-GPU (ppcie) box sends its full GPU + NVSwitch
        evidence here, at a quiet moment: on a fresh boot that is before any engine starts,
        since orders (and so any engine) come only after `admitted`.

        Receipts keep naming the join's or the last recheck's proof after a reconnect: the hub
        keeps a reconnect's proof only when it checks it, so its id may name nothing kept."""
        nonce, expires_at = challenge["nonce"], challenge["expires_at"]
        try:
            evidence = await self._collector.collect(
                nonce,
                expires_at,
                self._handler.current_model_release_id(),
                switch_evidence=challenge.get("switch_evidence", "required"),
            )
        except AttestError as exc:
            raise _HandshakeFailedError(exc.code) from exc
        except NotQuietError as exc:
            # A multi-GPU box proves its GPUs only when no answer is in flight; it redials.
            raise _HandshakeFailedError("not_quiet") from exc
        return evidence

    async def _next(
        self,
        conn: _Connection,
        allowed: set[str],
        timeout: float,  # noqa: ASYNC109
    ) -> dict[str, Any]:
        _, body = await self._next_typed(conn, allowed, timeout)
        return body

    async def _next_typed(
        self,
        conn: _Connection,
        allowed: set[str],
        timeout: float,  # noqa: ASYNC109
    ) -> tuple[str, dict[str, Any]]:
        async def go() -> tuple[str, dict[str, Any]]:
            while True:
                try:
                    raw = await conn.ws.recv()
                except ConnectionClosed as exc:
                    code = exc.rcvd.code if exc.rcvd else None
                    if code in REFUSED_CLOSE_CODES:
                        raise _RefusedError(exc.rcvd.reason or str(code), code) from exc
                    raise _HandshakeFailedError("closed_while_joining") from exc
                env = self._accept(conn, raw, allowed)
                if env is not None:
                    return env.type, env.body

        try:
            return await asyncio.wait_for(go(), timeout)
        except TimeoutError as exc:
            raise _HandshakeFailedError("handshake_timeout") from exc

    # ---- receiving --------------------------------------------------------------------------

    def _accept(
        self, conn: _Connection, raw: str | bytes, allowed: frozenset[str] | set[str]
    ) -> messages.Envelope | None:
        """Parse, check the type and the signing key, then the sequence. A frame that fails
        any step is dropped without an answer."""
        env: messages.Envelope | None = None
        try:
            env = messages.parse(raw, sender="platform")
            if env.type not in allowed:
                raise ProtocolError("unexpected_type")
            self._verify(conn, env)
            if env.seq <= conn.in_seq:
                raise ProtocolError("out_of_order")
        except ProtocolError as exc:
            conn.frames_dropped += 1
            log_event(
                log,
                "frame_dropped",
                level=logging.WARNING,
                reason=exc.code,
                type=env.type if env is not None else "",
                seq=env.seq if env is not None else -1,
                in_seq=conn.in_seq,
            )
            return None
        conn.in_seq = env.seq
        return env

    def _verify(self, conn: _Connection, env: messages.Envelope) -> None:
        if messages.signing_role(env.type, "platform") == "control":
            signing.verify(self.config.control_pubkey, env.raw)
            return
        if conn.encrypted:
            return  # no line-key signature on an encrypted line
        if conn.line_key is not None:
            signing.verify(conn.line_key, env.raw)
            return
        raise ProtocolError("unknown_key")

    async def _open_encrypted(self, conn: _Connection, raw: str | bytes) -> bytes:
        if conn.line_keys is None or not isinstance(raw, bytes | bytearray):
            raise LineCryptoError("bad_header")
        flags, payload = linecrypt.open_payload(
            conn.line_keys.hub_to_box(), conn.in_msg + 1, bytes(raw)
        )
        if flags & FLAG_COMPRESSED:
            payload = await asyncio.to_thread(linecrypt.inflate_raw, payload)
        conn.in_msg += 1
        return payload

    async def _close_line(self, conn: _Connection, code: str) -> None:
        log_event(log, "line_closed", level=logging.WARNING, reason=code)
        with contextlib.suppress(Exception):
            await conn.ws.close(4400, code)

    async def _incoming(self, conn: _Connection, raw: str | bytes) -> messages.Envelope | None:
        if not conn.encrypted:
            return self._accept(conn, raw, DISPATCHED)
        try:
            plain = await self._open_encrypted(conn, raw)
        except LineCryptoError as exc:
            await self._close_line(conn, exc.code)
            raise _LineClosedError(exc.code) from None
        return self._accept(conn, plain, DISPATCHED)

    async def _receive_loop(self, conn: _Connection) -> None:
        try:
            async for raw in conn.ws:
                env = await self._incoming(conn, raw)
                if env is not None:
                    self._dispatch(env)
        except ConnectionClosed:
            log_event(log, "line_closed")
        except _LineClosedError:
            pass

    # ---- dispatch ---------------------------------------------------------------------------

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _dispatch(self, env: messages.Envelope) -> None:
        if env.type == "order":
            self._spawn(self._guarded(env, self._run_order(env)))
        elif env.type in _SSH_TYPES:
            sid: str = env.body["session_id"]
            task = self._spawn(self._guarded(env, self._after(self._ssh_tail.get(sid), env)))
            self._ssh_tail[sid] = task
            if env.type == "ssh_close":
                task.add_done_callback(lambda t, s=sid: self._drop_tail(s, t))  # type: ignore[misc]
        else:
            self._spawn(self._guarded(env, self._handler.handle(env.type, env.body)))

    def _drop_tail(self, sid: str, task: asyncio.Task[None]) -> None:
        if self._ssh_tail.get(sid) is task:
            del self._ssh_tail[sid]

    async def _after(self, prev: asyncio.Task[None] | None, env: messages.Envelope) -> None:
        if prev is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await prev
        await self._handler.handle(env.type, env.body)

    async def _guarded(self, env: messages.Envelope, coro: Coroutine[Any, Any, None]) -> None:
        try:
            await coro
        except asyncio.CancelledError:
            raise
        except LineDownError:
            pass
        except Exception:
            log.log(
                logging.ERROR,
                "handler_error",
                exc_info=True,
                extra=event_extra("handler_error", type=env.type),
            )
            with contextlib.suppress(LineDownError):
                await self._answer_failure(env)

    async def _answer_failure(self, env: messages.Envelope) -> None:
        """A message the platform waits on is always answered, even when its handler broke:
        silence would leave the hub waiting out its own timeout."""
        body = env.body
        if env.type == "order":
            reply = {"order_id": body["order_id"], "ok": False, "code": INTERNAL_ERROR}
            await self.send("order_result", reply)
        elif env.type == "attest":
            nonce = body.get("nonce")
            echo = {"nonce": nonce} if keyset.nonce_shape_ok(nonce) else {}
            await self.send("attest_result", {"error": INTERNAL_ERROR, **echo})
        elif env.type in ("request", "e2e_request"):
            await self.send("failed", {"request_id": body["request_id"], "code": "engine_error"})

    async def _run_order(self, env: messages.Envelope) -> None:
        """Obey an order only if it passes every check; the result says what happened."""
        body = env.body
        code = await self._order_code(env)
        await self.send(
            "order_result", {"order_id": body["order_id"], "ok": code == OK, "code": code}
        )

    async def _order_code(self, env: messages.Envelope) -> str:
        body = env.body
        try:
            self._orders.check(env.raw, now_ms=self._clock_ms())
            args = ARGS[body["action"]].model_validate(body["args"])
        except (ProtocolError, KeyError, ValidationError):
            log_event(log, "order_refused", level=logging.WARNING, action=body["action"])
            return REFUSED
        return await self._handler.run_order(body["action"], args, body["expires_at"])


def _retry_after_s(exc: InvalidStatus) -> float:
    """Seconds a 429 asks the box to wait; anything else (or junk) asks for nothing."""
    if exc.response.status_code != 429:
        return 0.0
    try:
        return max(0.0, float(exc.response.headers.get("Retry-After", "0")))
    except ValueError:
        return 0.0


def _customer_gpu(handler: object) -> bool:
    """The handler's attestor gives fresh GPU evidence on request (a dstack box)."""
    attestor = getattr(handler, "attestor", None)
    return bool(getattr(attestor, "customer_gpu", False))
