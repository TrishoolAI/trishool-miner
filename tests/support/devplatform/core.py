"""Dev platform core: box connector, admission-lite, key release, requests, rechecks, bastion."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import re
import ssl
import time
import uuid
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from http import HTTPStatus
from pathlib import Path
from typing import Any

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import ValidationError
from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from trishool_miner.agent.weights import wrap_key
from trishool_miner.agent.weights.manifest import sign_manifest
from trishool_miner.protocol import linecrypt, messages, orders, signing
from trishool_miner.protocol.errors import ProtocolError
from trishool_miner.protocol.linecrypt import FLAG_COMPRESSED, LineCryptoError
from trishool_miner.protocol.objects import Declared, EvidenceObject
from trishool_miner.protocol.receipt import AttestationRecord, verify_receipt

from . import logs
from .admission import (
    ChallengeStore,
    IssuedChallenge,
    Verdict,
    check_challenge,
    derive_server_id,
    now_ms,
    verify_evidence,
)
from .config import DevConfig, MinerEntry
from .httpd import HttpRequest, HttpServer, respond, respond_json, send_head, serve_file

log = logging.getLogger("devplatform")  # the same logger as logs.log
CONNECT_PATH = "/v1/box/connect"
LOCAL_PEERS = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
HELLO_TIMEOUT_S = 5.0
_BOX_STATES = frozenset({"booted", "hardware_verified", "starting", "active", "draining", "failed"})


def _json_shape(obj: Any, nonces: list[str], depth: int = 0) -> Any:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "nonce" and isinstance(v, str):
                nonces.append(v)
        return {k: _json_shape(v, nonces, depth + 1) for k, v in obj.items()} if depth < 4 else "{}"
    if isinstance(obj, list):
        return [_json_shape(obj[0], nonces, depth + 1), len(obj)] if obj else []
    if isinstance(obj, str):
        return f"str[{len(obj)}]"
    return type(obj).__name__


def gpu_evidence_summary(ev: EvidenceObject) -> dict[str, Any]:
    """Shape of the GPU evidence for /admin/status: field names and sizes, never the blobs."""
    gpus = []
    for g in ev.gpus:
        e = g.evidence
        nonces: list[str] = []
        gpus.append(
            {
                "index": g.index,
                "vendor": e.get("vendor"),
                "format": e.get("format"),
                "evidence_json": _json_shape(e.get("evidence_json"), nonces),
                "nonces": nonces,
            }
        )
    return {
        "gpus": gpus,
        "inventory": [i.model_dump() for i in ev.gpu_inventory],
    }


class Timeline:
    """State timeline: (server_id, kind, from, to, reason), JSON lines, metadata only."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.entries: list[dict[str, Any]] = []
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, server_id: str, kind: str, frm: str | None, to: str, reason: str) -> None:
        entry = {
            "ts": now_ms(),
            "server_id": server_id,
            "kind": kind,
            "from": frm,
            "to": to,
            "reason": reason,
        }
        self.entries.append(entry)
        fields: dict[str, Any] = {"server_id": server_id, "state": kind, "from": frm, "to": to}
        logs.event("timeline", reason=reason, **fields)
        if self.path is not None:
            with self.path.open("a") as fh:
                fh.write(json.dumps(entry) + "\n")


@dataclass
class Release:
    release_id: str
    manifest: dict[str, Any]
    manifest_sig: str
    data_key: bytes
    directory: Path


@dataclass
class Pending:
    queue: asyncio.Queue[dict[str, Any]] = field(default_factory=asyncio.Queue)
    chunks: int = 0
    started: float = field(default_factory=time.monotonic)


@dataclass
class BoxConn:
    ws: ServerConnection
    hello: dict[str, Any]  # the `hello` body
    declared: Declared
    miner: MinerEntry
    session_pubkey: bytes
    kex_pubkey: bytes
    line_key: Ed25519PrivateKey = field(  # gitleaks:allow
        default_factory=Ed25519PrivateKey.generate
    )
    out_seq: int = 0
    in_seq: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    admitted: bool = False
    rec: ServerRec | None = None
    encrypted: bool = False
    line_keys: linecrypt.LineKeys | None = None
    in_msg: int = 0
    out_msg: int = 0

    @property
    def session_key(self) -> str:
        return signing.to_text(self.session_pubkey)


@dataclass
class ServerRec:
    server_id: str
    miner: MinerEntry
    session_pubkey: bytes
    state: str = "hardware_verified"
    connection: str = "connected"  # connected | offline
    conn: BoxConn | None = None
    # How the last line ended: the box's close frame (code, reason), or None for no close frame.
    line_end: tuple[int, str] | None = None
    last_heartbeat: float = field(default_factory=time.monotonic)
    last_heartbeat_ms: int | None = None
    beats: int = 0
    in_flight: int = 0
    gpu_health: list[Any] | None = None
    release_id: str | None = None
    host_key: str | None = None
    attestation_id: str | None = None
    errors: list[str] = field(default_factory=list)  # box-reported error codes
    rechecks: list[dict[str, Any]] = field(default_factory=list)
    pending: dict[str, Pending] = field(default_factory=dict)
    recheck_task: asyncio.Task[None] | None = None
    admissions: int = 0
    measurements: dict[str, Any] | None = None
    gpu_evidence: dict[str, Any] | None = None

    @property
    def engine_ready(self) -> bool:
        return self.state == "active"

    @property
    def usable(self) -> bool:
        return self.conn is not None and self.connection == "connected"


class SshTunnel:
    """One engineer SSH session over the line: bytes in/out of ssh_data, closed by either side."""

    def __init__(self, plat: Platform, rec: ServerRec, conn: BoxConn, session_id: str) -> None:
        self.plat, self.rec, self.conn, self.session_id = plat, rec, conn, session_id
        self.inbox: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.closed = False

    async def send(self, data: bytes) -> None:
        if not self.closed:
            await self.plat.send(
                self.conn,
                "ssh_data",
                {"session_id": self.session_id, "data": signing.to_text(data)},
            )

    async def close(self, reason: str = "client_closed") -> None:
        if self.closed:
            return
        self.closed = True
        self.plat.ssh_tunnels.pop(self.session_id, None)
        with contextlib.suppress(Exception):
            await self.plat.send(
                self.conn, "ssh_close", {"session_id": self.session_id, "reason": reason}
            )
        self.inbox.put_nowait(None)

    def box_closed(self) -> None:
        self.closed = True
        self.plat.ssh_tunnels.pop(self.session_id, None)
        self.inbox.put_nowait(None)


@dataclass
class Recording:
    session_id: str
    path: Path
    next_part: int = 0
    final: bool = False
    gaps: int = 0


class Platform:
    def __init__(self, cfg: DevConfig) -> None:
        self.cfg = cfg
        self.control_key: Ed25519PrivateKey = cfg.load_control_key()  # gitleaks:allow
        self.state_dir = cfg.path(cfg.state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.recordings_dir = self.state_dir / "recordings"
        self.timeline = Timeline(self.state_dir / "timeline.jsonl")
        self.challenges = ChallengeStore(int(cfg.challenge_ttl_s * 1000))
        self.servers: dict[str, ServerRec] = {}
        self.attestations: dict[str, AttestationRecord] = {}
        self.verifier_results: dict[str, dict[str, Any]] = {}
        self.request_log: list[dict[str, Any]] = []
        self.dropped: Counter[str] = Counter()
        self.refusals: list[str] = []
        self.weights_gets = 0
        self.recordings: dict[str, Recording] = {}
        self.ssh_tunnels: dict[str, SshTunnel] = {}
        self.release: Release | None = None
        self._live: dict[bytes, BoxConn] = {}
        self._waiters: dict[str, asyncio.Future[Verdict]] = {}
        self._orders: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self.order_log: list[dict[str, Any]] = []
        self._ws: Server | None = None
        self._http: dict[str, HttpServer] = {}
        self._tasks: list[asyncio.Task[None]] = []
        self.ws_port = 0
        self.admin_port = 0
        self.weights_port = 0

    # ---- lifecycle --------------------------------------------------------------------------

    @property
    def control_pubkey(self) -> str:
        return signing.public_key_text(self.control_key)

    @property
    def tls(self) -> bool:
        return bool(self.cfg.tls_cert and self.cfg.tls_key)

    @property
    def ws_url(self) -> str:
        return f"{'wss' if self.tls else 'ws'}://127.0.0.1:{self.ws_port}{CONNECT_PATH}"

    @property
    def admin_url(self) -> str:
        return f"http://127.0.0.1:{self.admin_port}"

    def load_release(self) -> None:
        cfg = self.cfg
        if not cfg.model_dir:
            return
        directory = cfg.path(cfg.model_dir)
        manifest = json.loads((directory / "manifest.json").read_text())
        if cfg.data_key_file is None:
            raise ValueError("data_key_file is required with model_dir")
        data_key = bytes.fromhex(cfg.path(cfg.data_key_file).read_text().strip())
        rid = str(manifest["model_release_id"])
        base = cfg.weights_public_url or f"http://127.0.0.1:{self.weights_port}"
        manifest["ciphertext_base_url"] = f"{base.rstrip('/')}/{rid}"
        if cfg.engine_settings:
            manifest["engine_settings"] = {
                **manifest.get("engine_settings", {}),
                **cfg.engine_settings,
            }
        sig = sign_manifest(manifest, self.control_key)  # always re-signed with the control key
        self.release = Release(rid, manifest, sig, data_key, directory)

    async def start(self) -> Platform:
        cfg = self.cfg
        host, port = cfg.listen_addr
        # weights first: the manifest needs the real port
        self._http["weights"] = HttpServer(self._weights_handler, *cfg.weights_addr, "weights")
        self._http["admin"] = HttpServer(self._admin_handler, *cfg.admin_addr, "admin")
        for h in self._http.values():
            await h.start()
        self.weights_port = self._http["weights"].port
        self.admin_port = self._http["admin"].port
        self.load_release()
        await self.start_listener(host, port)
        self._tasks.append(asyncio.create_task(self._liveness_loop()))
        logs.event("started", port=self.ws_port)
        return self

    async def start_listener(self, host: str | None = None, port: int | None = None) -> None:
        h, p = self.cfg.listen_addr
        ctx = None
        if self.tls:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            assert self.cfg.tls_cert and self.cfg.tls_key
            ctx.load_cert_chain(self.cfg.path(self.cfg.tls_cert), self.cfg.path(self.cfg.tls_key))
        self._ws = await serve(
            self._handle,
            host or h,
            p if port is None else port,
            ssl=ctx,
            # A 27 MiB customer body is one frame, larger than the body, and within 64 MiB.
            max_size=64 * 1024 * 1024,
            ping_interval=self.cfg.ping_interval_s,
            ping_timeout=self.cfg.ping_interval_s,
            process_request=self._process_request,
        )
        self.ws_port = self._ws.sockets[0].getsockname()[1]

    async def stop_listener(self, drop_connections: bool = True) -> None:
        if self._ws is None:
            return
        self._ws.close(close_connections=drop_connections)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._ws.wait_closed(), 5)
        self._ws = None

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        for rec in self.servers.values():
            if rec.recheck_task:
                rec.recheck_task.cancel()
        await self.stop_listener()
        for h in self._http.values():
            await h.stop()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t

    @staticmethod
    def _process_request(conn: ServerConnection, request: Any) -> Any:
        if request.path.split("?")[0] != CONNECT_PATH:
            return conn.respond(HTTPStatus.NOT_FOUND, "not found\n")
        return None

    async def wait_for(self, pred: Callable[[], bool], timeout: float = 15.0) -> None:  # noqa: ASYNC109
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return
            await asyncio.sleep(0.02)
        raise AssertionError("timeout waiting for condition")

    # ---- sending ----------------------------------------------------------------------------

    def make_env(self, conn: BoxConn, mtype: str, body: dict[str, Any]) -> dict[str, Any]:
        """Sign with the control key, or the line key on a plaintext line.

        An encrypted line does not use a line-key signature. ``order`` and ``weights_key``
        stay control-key signed.
        """
        conn.out_seq += 1
        env = {"v": messages.VERSION, "type": mtype, "seq": conn.out_seq, "body": body}
        if messages.signing_role(mtype, "platform") == "control":
            return signing.sign(self.control_key, env)
        if conn.encrypted:
            return env | {"sig": ""}
        return signing.sign(conn.line_key, env)

    async def send(
        self, conn: BoxConn, mtype: str, body: dict[str, Any], *, compress: bool = False
    ) -> None:
        async with conn.lock:
            raw = messages.encode(self.make_env(conn, mtype, body))
            if conn.encrypted and conn.line_keys is not None:
                conn.out_msg += 1
                frame = linecrypt.seal(
                    conn.line_keys.hub_to_box(), conn.out_msg, raw, compress=compress
                )
                await conn.ws.send(frame)
                return
            await conn.ws.send(raw.decode())

    async def send_envelope(self, conn: BoxConn, env: dict[str, Any]) -> None:
        """Send an already-built (possibly forged) envelope; used by tests."""
        await conn.ws.send(json.dumps(env))

    def issue_challenge(
        self,
        conn: BoxConn,
        purpose: str,
        *,
        model_release_id: str | None = None,
        ttl_ms: int | None = None,
    ) -> IssuedChallenge:
        return self.challenges.issue(
            purpose, conn.session_pubkey, model_release_id=model_release_id, ttl_ms=ttl_ms
        )

    async def order(
        self,
        conn: BoxConn,
        action: str,
        args: dict[str, Any],
        *,
        order_id: str | None = None,
        expires_in_ms: int = orders.ORDER_TTL_MS - 5_000,
    ) -> asyncio.Future[dict[str, Any]]:
        """Send an order; the future resolves with the box's `order_result` body."""
        oid = order_id or "ord-" + uuid.uuid4().hex[:16]
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._orders[oid] = fut
        await self.send(
            conn,
            "order",
            {
                "order_id": oid,
                "action": action,
                "args": args,
                "to": conn.session_key,
                "expires_at": now_ms() + expires_in_ms,
            },
        )
        return fut

    def _on_order_result(self, rec: ServerRec, body: dict[str, Any]) -> None:
        self.order_log.append({"server_id": rec.server_id, **body})
        del self.order_log[:-100]
        fut = self._orders.pop(str(body["order_id"]), None)
        if fut is not None and not fut.done():
            fut.set_result(body)
        if not body["ok"]:
            self._note_error(rec, str(body["code"]))

    # ---- connection handling ----------------------------------------------------------------

    async def _handle(self, ws: ServerConnection) -> None:
        conn = await self._hello(ws)
        if conn is None:
            return
        self._live[conn.session_pubkey] = conn
        try:
            ch = self.issue_challenge(conn, "admission")
            await self.send(conn, "challenge", ch.body())
            async for raw in ws:
                if not await self._on_frame(conn, raw):
                    break
        except ConnectionClosed:
            pass
        except Exception as exc:
            log.error(
                "connection_error",
                exc_info=True,
                extra={
                    "dp_event": "connection_error",
                    "dp_fields": {"error_type": type(exc).__name__},
                },
            )
        finally:
            if self._live.get(conn.session_pubkey) is conn:
                del self._live[conn.session_pubkey]
            await self._disconnected(conn)

    async def _close(self, ws: ServerConnection, code: int, reason: str) -> None:
        with contextlib.suppress(ConnectionClosed):
            await ws.close(code, reason)

    async def _hello(self, ws: ServerConnection) -> BoxConn | None:
        try:
            raw = await asyncio.wait_for(ws.recv(), HELLO_TIMEOUT_S)
            env = messages.parse(raw, sender="box")
            if env.type != "hello":
                raise ProtocolError("unexpected_type")
            signing.verify(env.body["session_key"], env.raw)  # signed by the key it carries
            pub = signing.from_text(env.body["session_key"])
            declared = Declared.model_validate(env.body["declared"])
            kex = signing.from_text(declared.kex_key)
        except (ProtocolError, ValidationError, TimeoutError, ConnectionClosed) as exc:
            reason = exc.code if isinstance(exc, ProtocolError) else type(exc).__name__
            self.dropped["hello_" + reason] += 1
            logs.event("hello_dropped", reason=reason)
            await self._close(ws, 4408 if isinstance(exc, TimeoutError) else 4401, reason)
            return None
        miner = self.cfg.miner_by_key(env.body["miner_key"])
        conn = BoxConn(ws, env.body, declared, miner or MinerEntry("", "", ""), pub, kex)
        conn.in_seq = env.seq
        if miner is None:
            await self._refuse(conn, "miner_key", "unknown_miner_key")
            return None
        if pub in self._live:
            self.refusals.append("one_line_per_box")
            await self._close(ws, 4409, "second_line")
            return None
        return conn

    async def _refuse(self, conn: BoxConn, code: str, reason: str) -> None:
        self.refusals.append(code)
        logs.event("refused", failed_check=code, reason=reason)
        with contextlib.suppress(ConnectionClosed):
            await self.send(conn, "refused", {"code": code})
        await self._close(conn.ws, 4403, code)

    def _unwrap(self, conn: BoxConn, raw: str | bytes) -> bytes:
        if conn.line_keys is None or not isinstance(raw, bytes | bytearray):
            raise LineCryptoError("bad_header")
        flags, payload = linecrypt.open_payload(
            conn.line_keys.box_to_hub(), conn.in_msg + 1, bytes(raw)
        )
        if flags & FLAG_COMPRESSED:
            payload = linecrypt.inflate_raw(payload)
        conn.in_msg += 1
        return payload

    async def _on_frame(self, conn: BoxConn, raw: str | bytes) -> bool:
        """False once the line has been closed."""
        if conn.encrypted:
            try:
                raw = self._unwrap(conn, raw)
            except LineCryptoError as exc:
                self.dropped[exc.code] += 1
                logs.event("frame_dropped", reason=exc.code)
                await self._close(conn.ws, 4400, exc.code)
                return False
        try:
            env = messages.parse(raw, sender="box")
            signing.verify(conn.session_key, env.raw)
            if env.seq <= conn.in_seq:
                raise ProtocolError("out_of_order")
        except ProtocolError as exc:
            self.dropped[exc.code] += 1
            logs.event("frame_dropped", reason=exc.code)
            auth = exc.code in ("bad_signature", "bad_key", "unknown_key", "session_mismatch")
            await self._close(conn.ws, 4401 if auth else 4400, exc.code)
            return False
        conn.in_seq = env.seq
        body = env.body
        if env.type == "evidence":
            await self._on_evidence(conn, body)
            return True
        rec = conn.rec
        if not conn.admitted or rec is None:
            self.dropped["not_admitted"] += 1
        elif env.type == "heartbeat":
            self._on_heartbeat(rec, body)
        elif env.type == "status":
            self._on_status(rec, body)
        elif env.type == "order_result":
            self._on_order_result(rec, body)
        elif env.type == "chunk":
            self._on_chunk(rec, body)
        elif env.type == "failed":
            self._on_failed(rec, body)
        elif env.type == "done":
            self._on_done(conn, rec, body)
        elif env.type == "ssh_data":
            t = self.ssh_tunnels.get(body["session_id"])
            if t is not None:
                t.inbox.put_nowait(signing.from_text(body["data"]))
        elif env.type == "ssh_close":
            t = self.ssh_tunnels.get(body["session_id"])
            if t is not None:
                t.box_closed()
        elif env.type == "ssh_recording":
            self._on_recording(body)
        return True

    async def _disconnected(self, conn: BoxConn) -> None:
        if conn.line_keys is not None:
            conn.line_keys.forget()
            conn.line_keys = None
        rec = conn.rec
        if rec is None or rec.conn is not conn:
            return
        rec.conn = None
        rcvd = conn.ws.protocol.close_rcvd
        rec.line_end = None if rcvd is None else (rcvd.code, rcvd.reason)
        self._set_connection(rec, "offline", "disconnected")
        if rec.recheck_task:
            rec.recheck_task.cancel()
        for rid, p in list(rec.pending.items()):
            self._record_request(rec, rid, p, "stream_interrupted", None, None)
            p.queue.put_nowait({"kind": "interrupted"})
        for t in [t for t in self.ssh_tunnels.values() if t.conn is conn]:
            t.box_closed()

    # ---- state ------------------------------------------------------------------------------

    def _set_state(self, rec: ServerRec, to: str, reason: str) -> None:
        if rec.state != to:
            self.timeline.add(rec.server_id, "state", rec.state, to, reason)
            rec.state = to

    def _set_connection(self, rec: ServerRec, to: str, reason: str) -> None:
        if rec.connection != to:
            self.timeline.add(rec.server_id, "connection", rec.connection, to, reason)
            rec.connection = to

    def _mirror_state(self, rec: ServerRec, state: str, reason: str) -> None:
        if state not in _BOX_STATES or state == rec.state:
            return
        if rec.state in ("declared", "failed") and state in ("booted", "hardware_verified"):
            return  # the box lags behind a platform-side transition
        if rec.state == "failed" and rec.release_id is None:
            return
        self._set_state(rec, state, reason)

    def _note_error(self, rec: ServerRec, code: str) -> None:
        rec.errors.append(code)
        del rec.errors[:-50]
        logs.event("box_error", server_id=rec.server_id, code=code)

    def _on_status(self, rec: ServerRec, body: dict[str, Any]) -> None:
        self._mirror_state(rec, body["state"], "box_status")
        if body["error_code"]:
            self._note_error(rec, body["error_code"])
        health = body["detail"].get("gpu_health")
        if isinstance(health, list):
            rec.gpu_health = health

    def _on_heartbeat(self, rec: ServerRec, body: dict[str, Any]) -> None:
        rec.last_heartbeat = time.monotonic()
        rec.last_heartbeat_ms = now_ms()
        rec.beats += 1
        rec.in_flight = body["in_flight"]
        if rec.connection == "offline" and rec.conn is not None:
            self._set_connection(rec, "connected", "heartbeat_resumed")

    async def _liveness_loop(self) -> None:
        while True:
            await asyncio.sleep(self.cfg.offline_check_s)
            for rec in list(self.servers.values()):
                if (
                    rec.conn is not None
                    and rec.connection == "connected"
                    and time.monotonic() - rec.last_heartbeat > self.cfg.offline_after_s
                ):
                    self._set_connection(rec, "offline", "heartbeat_timeout")

    # ---- admission / load_model / recheck ---------------------------------------------------

    def _verify(
        self, conn: BoxConn, ev: EvidenceObject, nonce: str, manifest: dict[str, Any] | None = None
    ) -> Verdict:
        ch = self.challenges.get(nonce)
        verdict = verify_evidence(
            ev,
            ch,
            session_pubkey=conn.session_pubkey,
            allow_fake_quotes=self.cfg.allow_fake_quotes,
            require_gpus=self.cfg.require_gpus,
            manifest=manifest,
            expected_compose_hashes=self.cfg.expected_compose_hashes,
            binding_level=conn.declared.binding or 1,
        )
        if ch is not None:
            ch.used = True  # single use, whatever the outcome
        return verdict

    async def _dstack_verifier(self, ev: EvidenceObject) -> dict[str, Any] | None:
        url = self.cfg.dstack_verifier_url
        if not url or ev.cpu.quote.startswith(b"FAKEQUOTE".hex()):
            return None
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                r = await client.post(
                    url, json={"quote": ev.cpu.quote, "event_log": ev.cpu.event_log}
                )
            return {"status": r.status_code, "verdict": r.json() if r.content else None}
        except (httpx.HTTPError, ValueError) as exc:
            return {"error": type(exc).__name__}

    async def _on_evidence(self, conn: BoxConn, body: dict[str, Any]) -> None:
        nonce, raw = body["nonce"], body["evidence"]
        ch = self.challenges.get(nonce)
        if not conn.admitted:
            await self._admit(conn, nonce, raw)
            return
        rec = conn.rec
        if rec is None or ch is None or ch.purpose == "admission":
            self.dropped["evidence_unexpected"] += 1
            return
        try:
            ev = EvidenceObject.model_validate(raw)
        except ValidationError:
            verdict = Verdict("bad_evidence", "shape")
            self.challenges.get(nonce).used = True  # type: ignore[union-attr]
        else:
            manifest = self.release.manifest if self.release else None
            verdict = self._verify(conn, ev, nonce, manifest)
        waiter = self._waiters.pop(nonce, None)
        if waiter is not None and not waiter.done():
            waiter.set_result(verdict)
        if ch.purpose == "load_model":
            await self._on_load_model_evidence(conn, rec, raw, verdict)
        elif ch.purpose == "recheck" and waiter is None:
            self._record_recheck(rec, verdict, "unsolicited")

    async def _admit(self, conn: BoxConn, nonce: str, raw: dict[str, Any]) -> None:
        ev: EvidenceObject | None = None
        if raw:
            try:
                ev = EvidenceObject.model_validate(raw)
            except ValidationError:
                await self._refuse(conn, "bad_evidence", "shape")
                return
            ch = self.challenges.get(nonce)
            verdict = self._verify(conn, ev, nonce)
            same_session = False
        else:
            # same-session reconnect: only the nonce and the signature are checked
            ch = self.challenges.get(nonce)
            verdict = check_challenge(ch, conn.session_pubkey) or Verdict(None)
            if ch is not None:
                ch.used = True
            same_session = True
        if ch is not None and ch.purpose != "admission":
            verdict = Verdict("challenge", "wrong_purpose")
        if not verdict.ok:
            assert verdict.failed_check
            logs.event("admission_refused", failed_check=verdict.failed_check)
            await self._refuse(conn, verdict.failed_check, verdict.reason)
            return
        if ev is not None:
            server_id = derive_server_id(conn.miner.hotkey, ev)
            old = self.servers.get(server_id)
        else:
            old = next(
                (r for r in self.servers.values() if r.session_pubkey == conn.session_pubkey), None
            )
            if old is None:
                await self._refuse(conn, "evidence_required", "unknown_session")
                return
            server_id = old.server_id
        if old is not None and old.conn is not None and old.conn is not conn:
            self.refusals.append("one_line_per_box")
            await self._close(conn.ws, 4409, "second_line")
            return
        verifier = await self._dstack_verifier(ev) if ev is not None else None
        same_session = old is not None and old.session_pubkey == conn.session_pubkey
        rec = old or ServerRec(server_id, conn.miner, conn.session_pubkey)
        first = old is None
        if first:
            self.servers[server_id] = rec
            self.timeline.add(server_id, "state", None, "hardware_verified", "admitted")
        rec.conn, conn.rec, conn.admitted = conn, rec, True
        rec.session_pubkey = conn.session_pubkey
        rec.host_key = conn.declared.host_key
        rec.admissions += 1
        if ev is not None:
            rec.measurements = verdict.measurements
            rec.gpu_evidence = gpu_evidence_summary(ev)
        if verdict.measurements is not None:
            logs.event("admission_measurements", server_id=server_id, **verdict.measurements)
        rec.last_heartbeat = time.monotonic()
        if not same_session and not first:
            rec.release_id = None  # a fresh boot: nothing loaded yet
            self._set_state(rec, "hardware_verified", "new_session")
        self._set_connection(rec, "connected", "admitted")
        if ev is not None and not (same_session and rec.attestation_id is not None):
            # the attestation id is the admission report_data (hex): receipts name it. A box
            # coming back on its session sends full evidence too (checked above); like the
            # hub with a fresh proof, its record keeps the proof receipts already name.
            att_id = ev.report_data
            self.attestations[att_id] = AttestationRecord(
                attestation_id=att_id,
                session_pubkey=conn.session_pubkey,
                nonce=nonce,
                model_release_id=ev.model_release_id,
                report_data=bytes.fromhex(ev.report_data),
                verdict="pass",
                admitted_at=now_ms(),
            )
            if verifier is not None:
                self.verifier_results[att_id] = verifier
            rec.attestation_id = att_id
        logs.event("admitted", server_id=server_id, attestation_id=rec.attestation_id)
        body: dict[str, Any] = {
            "server_id": server_id,
            "heartbeat_s": self.cfg.heartbeat_s,
            "nonce": nonce,
        }
        if self.cfg.encrypt_line:
            line_kex, keys = linecrypt.hub_line_keys(conn.kex_pubkey)
            conn.line_keys = keys
            body["line_kex"] = signing.to_text(line_kex)
            body["enc"] = "aes-256-gcm"
        else:
            body["line_key"] = signing.public_key_text(conn.line_key)
            body["enc"] = "none"
        await self.send(conn, "admitted", body)
        conn.encrypted = self.cfg.encrypt_line
        self._start_rechecks(rec)
        if (
            self.cfg.auto_declare_model
            and self.release is not None
            and rec.state in ("hardware_verified", "booted")
        ):
            self._tasks.append(asyncio.create_task(self._auto_declare(rec)))

    async def _auto_declare(self, rec: ServerRec) -> None:
        with contextlib.suppress(Exception):
            await self.declare(rec.server_id)

    async def declare(self, server_id: str, release_id: str | None = None) -> dict[str, Any]:
        rec = self.servers.get(server_id)
        if rec is None or rec.conn is None:
            raise LookupError("box not connected")
        rel = self.release
        if rel is None or release_id not in (None, rel.release_id):
            raise LookupError("unknown release")
        conn = rec.conn
        ch = self.issue_challenge(conn, "load_model", model_release_id=rel.release_id)
        self._set_state(rec, "declared", "declared")
        await self.order(
            conn,
            "load_model",
            {
                "model_release_id": rel.release_id,
                "manifest": rel.manifest,
                "manifest_sig": rel.manifest_sig,
                "nonce": ch.nonce,
            },
        )
        return {"server_id": server_id, "release_id": rel.release_id}

    async def _on_load_model_evidence(
        self, conn: BoxConn, rec: ServerRec, raw: dict[str, Any], verdict: Verdict
    ) -> None:
        rel = self.release
        if not verdict.ok or rel is None or raw.get("model_release_id") != rel.release_id:
            code = verdict.failed_check or "release"
            logs.event("key_refused", server_id=rec.server_id, failed_check=code)
            self.refusals.append(code)
            self._set_state(rec, "failed", f"key_refused_{code}")
            return
        rec.release_id = rel.release_id
        await self.send(
            conn,
            "weights_key",
            {
                "model_release_id": rel.release_id,
                **wrap_key(rel.data_key, conn.kex_pubkey, rel.release_id),
            },
        )
        logs.event("key_released", server_id=rec.server_id, release_id=rel.release_id)

    # ---- rechecks ---------------------------------------------------------------------------

    def _start_rechecks(self, rec: ServerRec) -> None:
        lo, hi = self.cfg.recheck_min_s, self.cfg.recheck_max_s
        if lo is None or hi is None:
            return
        if rec.recheck_task:
            rec.recheck_task.cancel()
        rec.recheck_task = asyncio.create_task(self._recheck_loop(rec, lo, hi))

    async def _recheck_loop(self, rec: ServerRec, lo: float, hi: float) -> None:
        while True:
            await asyncio.sleep(random.uniform(lo, hi))  # noqa: S311
            if rec.usable and rec.state in ("active", "hardware_verified"):
                with contextlib.suppress(LookupError):
                    await self.recheck(rec.server_id)

    async def recheck(self, server_id: str) -> dict[str, Any]:
        rec = self.servers.get(server_id)
        if rec is None or rec.conn is None:
            raise LookupError("box not connected")
        conn = rec.conn
        release = rec.release_id if rec.state in ("active", "draining") else None
        ch = self.issue_challenge(conn, "recheck", model_release_id=release)
        fut: asyncio.Future[Verdict] = asyncio.get_running_loop().create_future()
        self._waiters[ch.nonce] = fut
        result = await self.order(conn, "recheck", {"nonce": ch.nonce})
        await asyncio.wait(
            {fut, result}, timeout=self.cfg.recheck_window_s, return_when=asyncio.FIRST_COMPLETED
        )
        if not fut.done():
            self._waiters.pop(ch.nonce, None)
            if not result.done():
                self._set_connection(rec, "offline", "recheck_timeout")
            return self._record_recheck(rec, None, "no_answer")
        return self._record_recheck(rec, fut.result(), "answered")

    def _record_recheck(self, rec: ServerRec, verdict: Verdict | None, how: str) -> dict[str, Any]:
        passed = verdict is not None and verdict.ok
        result = {
            "ts": now_ms(),
            "passed": passed,
            "how": how,
            "failed_check": None if verdict is None else verdict.failed_check,
        }
        rec.rechecks.append(result)
        logs.event("recheck", server_id=rec.server_id, ok=passed, reason=how)
        if verdict is not None and not verdict.ok:  # refused proof = failed + attestation revoked
            self._set_state(rec, "failed", "recheck_refused")
            if rec.attestation_id in self.attestations:
                old = self.attestations[rec.attestation_id]
                self.attestations[rec.attestation_id] = replace(old, revoked_at=now_ms())
        return result

    # ---- requests ---------------------------------------------------------------------------

    def _pick(self, server_id: str | None) -> ServerRec | None:
        cands = [
            r
            for r in self.servers.values()
            if r.usable and r.state == "active" and (server_id in (None, r.server_id))
        ]
        return min(cands, key=lambda r: len(r.pending), default=None)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
        *,
        client_nonce: str | None = None,
        cache_salt: str = "dev-cache",
        server_id: str | None = None,
    ) -> AsyncGenerator[dict[str, Any]]:
        """Relay one request. Yields {'kind': chunk|done|error|interrupted, ...} events."""
        rec = self._pick(server_id)
        if rec is None or rec.conn is None:
            yield {"kind": "error", "code": "no_active_box"}
            return
        params = dict(params or {})
        params.pop("cache_salt", None)
        rid = "req-" + uuid.uuid4().hex[:16]
        pending = Pending()
        rec.pending[rid] = pending
        conn = rec.conn
        finished = False
        try:
            payload = {
                **params,
                "model": str(params.pop("model", None) or rec.release_id or "default"),
                "messages": messages,
                "trishool": {
                    "client_nonce": client_nonce,
                    "cache_salt": cache_salt,
                },
            }
            await self.send(conn, "request", {"request_id": rid, "payload": json.dumps(payload)})
            while True:
                try:
                    ev = await asyncio.wait_for(pending.queue.get(), self.cfg.request_timeout_s)
                except TimeoutError:
                    rec.pending.pop(rid, None)
                    self._record_request(rec, rid, pending, "timeout", None, None)
                    yield {"kind": "error", "code": "timeout", "request_id": rid}
                    return
                ev["request_id"] = rid
                finished = ev["kind"] != "chunk"
                yield ev
                if finished:
                    return
        finally:
            rec.pending.pop(rid, None)
            if not finished and rec.conn is conn:  # nobody is reading any more: stop the answer
                with contextlib.suppress(Exception):
                    await self.send(conn, "cancel", {"request_id": rid})

    def _on_chunk(self, rec: ServerRec, body: dict[str, Any]) -> None:
        p = rec.pending.get(body["request_id"])
        if p is not None:
            p.chunks += 1
            p.queue.put_nowait({"kind": "chunk", "data": body["data"]})

    def _on_failed(self, rec: ServerRec, body: dict[str, Any]) -> None:
        code = body["code"]
        self._note_error(rec, code)
        rid = body["request_id"]
        p = rec.pending.pop(rid, None)
        if p is not None:
            self._record_request(rec, rid, p, f"failed:{code}", None, None)
            p.queue.put_nowait({"kind": "error", "code": code})

    def _on_done(self, conn: BoxConn, rec: ServerRec, body: dict[str, Any]) -> None:
        rid = body["request_id"]
        p = rec.pending.pop(rid, None)
        if p is None:
            return
        receipt = body["receipt"]
        res = verify_receipt(
            receipt,
            conn.session_pubkey,
            attestation_lookup=self.attestations.get,
            release_check=lambda r: (
                r.get("server_id") == rec.server_id
                and r.get("request_id") == rid
                and (rec.release_id is None or r.get("model_release_id") == rec.release_id)
            ),
        )
        verify = {"ok": res.ok, "failed_step": res.failed_step}
        self._record_request(rec, rid, p, str(receipt.get("outcome")), verify, receipt)
        p.queue.put_nowait({"kind": "done", "receipt": receipt, "verify": verify})

    def _record_request(
        self,
        rec: ServerRec,
        rid: str,
        p: Pending,
        outcome: str,
        verify: dict[str, Any] | None,
        receipt: Any,
    ) -> None:
        tokens = receipt.get("tokens") if isinstance(receipt, dict) else None
        entry = {
            "ts": now_ms(),
            "request_id": rid,
            "server_id": rec.server_id,
            "outcome": outcome,
            "chunks": p.chunks,
            "receipt": receipt is not None,
            "receipt_id": receipt.get("receipt_id") if isinstance(receipt, dict) else None,
            "verify_ok": None if verify is None else verify["ok"],
            "failed_step": None if verify is None else verify["failed_step"],
            "tokens": tokens,
        }
        self.request_log.append(entry)
        logs.event(
            "request",
            request_id=rid,
            server_id=rec.server_id,
            outcome=outcome,
            chunks=p.chunks,
            ok=entry["verify_ok"],
            failed_step=entry["failed_step"],
        )
        with (self.state_dir / "requests.jsonl").open("a") as fh:
            fh.write(json.dumps(entry) + "\n")

    # ---- engineer SSH bastion ---------------------------------------------------------------

    async def open_ssh(self, server_id: str) -> SshTunnel:
        rec = self.servers.get(server_id)
        if rec is None or rec.conn is None:
            raise LookupError("box not connected")
        sid = "ssh-" + uuid.uuid4().hex[:16]
        tunnel = SshTunnel(self, rec, rec.conn, sid)
        self.ssh_tunnels[sid] = tunnel
        self.recordings[sid] = Recording(sid, self.recordings_dir / f"{sid}.cast")
        await self.send(rec.conn, "ssh_open", {"session_id": sid})
        logs.event("ssh_open", server_id=server_id, session_id=sid)
        return tunnel

    def _on_recording(self, body: dict[str, Any]) -> None:
        sid = body["session_id"]
        r = self.recordings.get(sid)
        if r is None or not _SAFE_ID.fullmatch(sid):
            self.dropped["recording_unknown_session"] += 1
            return
        part = body["part"]
        if part != r.next_part:
            r.gaps += 1
            logs.event("recording_gap", session_id=sid, part=part)
            return
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        with r.path.open("ab") as fh:
            fh.write(signing.from_text(body["data"]))
        r.next_part += 1
        r.final = r.final or body["final"]
        logs.event("recording_part", session_id=sid, part=part, final=r.final)

    # ---- weights HTTP -----------------------------------------------------------------------

    async def _weights_handler(self, req: HttpRequest) -> None:
        rel = self.release
        if req.method not in ("GET", "HEAD") or rel is None:
            await respond(req, 404)
            return
        prefix = f"/{rel.release_id}/"
        if not req.path.startswith(prefix) or not req.path.endswith(".wenc"):
            await respond(req, 404)
            return
        sub = req.path[len(prefix) :]
        target = (rel.directory / sub).resolve()
        if not target.is_relative_to(rel.directory.resolve()):
            await respond(req, 403)
            return
        if req.method == "GET":
            self.weights_gets += 1
        await serve_file(req, target)

    # ---- admin HTTP -------------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        return {
            "control_pubkey": self.control_pubkey,
            "release_id": self.release.release_id if self.release else None,
            "weights_gets": self.weights_gets,
            "dropped": dict(self.dropped),
            "refusals": list(self.refusals),
            "servers": [
                {
                    "server_id": r.server_id,
                    "state": r.state,
                    "connection": r.connection,
                    "hotkey": r.miner.hotkey,
                    "session_key_id": signing.key_id(r.session_pubkey),
                    "release_id": r.release_id,
                    "attestation_id": r.attestation_id,
                    "engine_ready": r.engine_ready,
                    "in_flight": r.in_flight,
                    "gpu_health": r.gpu_health,
                    "beats": r.beats,
                    "last_heartbeat_age_s": round(now - r.last_heartbeat, 1),
                    "admissions": r.admissions,
                    "errors": r.errors[-10:],
                    "rechecks": r.rechecks[-10:],
                    "measurements": r.measurements,
                    "gpu_evidence": r.gpu_evidence,
                }
                for r in self.servers.values()
            ],
        }

    def _only_server(self, body: dict[str, Any]) -> str:
        sid = body.get("server_id")
        if sid:
            return str(sid)
        live = [r.server_id for r in self.servers.values() if r.usable]
        if len(live) != 1:
            raise LookupError("server_id required")
        return live[0]

    async def _admin_handler(self, req: HttpRequest) -> None:
        if req.peer not in LOCAL_PEERS:
            await respond_json(req, 403, {"error": "localhost only"})
            return
        try:
            await self._admin_route(req)
        except LookupError as exc:
            await respond_json(req, 404, {"error": str(exc)})
        except (ValueError, TypeError, KeyError) as exc:
            await respond_json(req, 400, {"error": type(exc).__name__})

    async def _admin_route(self, req: HttpRequest) -> None:
        path, method = req.path.rstrip("/"), req.method
        if method == "GET" and path == "/admin/status":
            await respond_json(req, 200, self.status())
        elif method == "GET" and path == "/admin/timeline":
            await respond_json(req, 200, self.timeline.entries)
        elif method == "GET" and path == "/admin/requests":
            await respond_json(req, 200, self.request_log)
        elif method == "GET" and path == "/admin/recordings":
            await respond_json(
                req,
                200,
                [
                    {"session_id": r.session_id, "final": r.final, "parts": r.next_part}
                    for r in self.recordings.values()
                ],
            )
        elif method == "POST" and path.startswith("/admin/ssh/"):
            await self._admin_ssh(req, path.rsplit("/", 1)[1])
        elif method == "POST" and path == "/v1/chat/completions":
            await self._admin_chat(req)
        elif method == "POST" and path in (
            "/admin/declare",
            "/admin/drain",
            "/admin/restart_engine",
            "/admin/recheck",
        ):
            body = req.json()
            sid = self._only_server(body)
            if path == "/admin/declare":
                out = await self.declare(sid, body.get("release_id"))
            elif path == "/admin/recheck":
                out = await self.recheck(sid)
            else:
                rec = self.servers[sid]
                if rec.conn is None:
                    raise LookupError("box not connected")
                if path == "/admin/drain":
                    args = {
                        "reason": body.get("reason", "admin"),
                        "deadline_s": int(body.get("deadline_s", 900)),
                    }
                    await self.order(rec.conn, "drain", args)
                    self._set_state(rec, "draining", "drain")
                else:
                    await self.order(
                        rec.conn, "restart_engine", {"reason": body.get("reason", "admin")}
                    )
                out = {"server_id": sid}
            await respond_json(req, 200, out)
        else:
            await respond_json(req, 404, {"error": "no such route"})

    async def _admin_ssh(self, req: HttpRequest, server_id: str) -> None:
        tunnel = await self.open_ssh(server_id)
        rec = tunnel.rec
        await send_head(
            req,
            200,
            {
                "Content-Type": "application/octet-stream",
                "X-Session-Id": tunnel.session_id,
                "X-Host-Key": rec.host_key or "",
            },
            length=None,
        )

        async def to_client() -> None:
            while (data := await tunnel.inbox.get()) is not None:
                req.writer.write(data)
                await req.writer.drain()

        async def to_box() -> None:
            while data := await req.reader.read(16384):
                await tunnel.send(data)

        tasks = [asyncio.create_task(to_client()), asyncio.create_task(to_box())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            await tunnel.close()

    async def _admin_chat(self, req: HttpRequest) -> None:
        body = req.json()
        messages = body.get("messages")
        if not isinstance(messages, list):
            raise ValueError("messages required")
        stream = bool(body.get("stream", True))
        params = {
            k: v
            for k, v in body.items()
            if k not in ("messages", "stream", "tier", "client_nonce", "server_id", "cache_salt")
        }
        salt = body.get("cache_salt", "dev-cache")
        if not isinstance(salt, str) or not salt:
            raise ValueError("cache_salt required")
        events = self.chat(
            messages,
            params,
            client_nonce=body.get("client_nonce"),
            cache_salt=salt,
            server_id=body.get("server_id"),
        )
        if stream:
            await self._sse(req, events)
        else:
            await self._aggregate(req, events)

    async def _sse(self, req: HttpRequest, events: AsyncIterator[dict[str, Any]]) -> None:
        await send_head(
            req,
            200,
            {"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            length=None,
        )

        async def emit(data: str) -> None:
            req.writer.write(f"data: {data}\n\n".encode())
            await req.writer.drain()

        held: list[str] = []  # the events of the latest chunk, not sent yet
        async for ev in events:
            kind = ev["kind"]
            if kind == "chunk":
                for event in held:
                    await emit(event)
                held = sse_events(ev["data"])
                continue
            if kind == "done":
                last = json.loads(held.pop()) if held else {"object": "trishool.receipt"}
                last["trishool_receipt"] = {"receipt": ev["receipt"], "verify": ev["verify"]}
                for event in held:
                    await emit(event)
                await emit(json.dumps(last))
            else:
                for event in held:
                    await emit(event)
                code = "stream_interrupted" if kind == "interrupted" else ev.get("code", "error")
                await emit(
                    json.dumps({"error": {"code": code, "request_id": ev.get("request_id")}})
                )
            held = []
            break
        else:
            for event in held:
                await emit(event)
        await emit("[DONE]")

    async def _aggregate(self, req: HttpRequest, events: AsyncIterator[dict[str, Any]]) -> None:
        text: list[str] = []
        usage: Any = None
        async for ev in events:
            if ev["kind"] == "chunk":
                for event in sse_events(ev["data"]):
                    d = json.loads(event)
                    usage = d.get("usage", usage)
                    for c in d.get("choices", []):
                        text.append((c.get("delta") or {}).get("content") or "")
            elif ev["kind"] == "done":
                await respond_json(
                    req,
                    200,
                    {
                        "object": "chat.completion",
                        "choices": [{"message": {"role": "assistant", "content": "".join(text)}}],
                        "usage": usage,
                        "trishool_receipt": {"receipt": ev["receipt"], "verify": ev["verify"]},
                    },
                )
                return
            else:
                code = "stream_interrupted" if ev["kind"] == "interrupted" else ev.get("code")
                await respond_json(req, 502, {"error": {"code": code}})
                return


def sse_events(data: str) -> list[str]:
    """The JSON of each whole `data: ...` event in a chunk."""
    return [part.removeprefix("data: ") for part in data.split("\n\n") if part.startswith("data: ")]


__all__ = ["BoxConn", "Platform", "ServerRec", "Timeline", "sse_events"]
