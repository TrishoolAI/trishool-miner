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
from trishool_miner.protocol.envelope import (
    EnvelopeRejectedError,
    EnvelopeVerifier,
    SeqCounter,
    sign_envelope,
)
from trishool_miner.protocol.keys import (
    b64url_decode,
    b64url_encode,
    load_public_key,
    public_key_b64,
    public_key_bytes,
)
from trishool_miner.protocol.messages import (
    BOX_TO_PLATFORM,
    Evidence,
    Hello,
    parse_body,
)
from trishool_miner.protocol.receipt import AttestationRecord, session_key_id, verify_receipt

from . import logs
from .admission import (
    ChallengeStore,
    IssuedChallenge,
    Verdict,
    derive_server_id,
    now_ms,
    verify_evidence,
)
from .config import DevConfig, MinerEntry
from .httpd import HttpRequest, HttpServer, respond, respond_json, send_head, serve_file

CONNECT_PATH = "/v1/box/connect"
LOCAL_PEERS = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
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


def gpu_evidence_summary(ev: Evidence) -> dict[str, Any]:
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
                "evidence_hex_len": len(str(e.get("evidence_hex") or "")),
                "evidence_json": _json_shape(e.get("evidence_json"), nonces),
                "nonces": nonces,
            }
        )
    return {
        "gpus": gpus,
        "raw_fields": sorted(ev.gpu_raw or {}),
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
    hello: Hello
    miner: MinerEntry
    session_pubkey: bytes
    kex_pubkey: bytes
    verifier: EnvelopeVerifier
    seq: SeqCounter = field(default_factory=SeqCounter)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    admitted: bool = False
    rec: ServerRec | None = None

    @property
    def conn_id(self) -> str:
        return self.hello.conn_id


@dataclass
class ServerRec:
    server_id: str
    miner: MinerEntry
    session_pubkey: bytes
    state: str = "hardware_verified"
    connection: str = "connected"  # connected | offline
    conn: BoxConn | None = None
    last_heartbeat: float = field(default_factory=time.monotonic)
    last_heartbeat_ms: int | None = None
    beats: int = 0
    in_flight: int = 0
    engine_ready: bool = False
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
                {"session_id": self.session_id, "data": b64url_encode(data)},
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
        self._ws: Server | None = None
        self._http: dict[str, HttpServer] = {}
        self._tasks: list[asyncio.Task[None]] = []
        self.ws_port = 0
        self.admin_port = 0
        self.weights_port = 0

    # ---- lifecycle --------------------------------------------------------------------------

    @property
    def control_pubkey(self) -> str:
        return public_key_b64(self.control_key)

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
            max_size=16 * 1024 * 1024,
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
        return sign_envelope(mtype, conn.seq.next(), body, self.control_key, conn=conn.conn_id)

    async def send(self, conn: BoxConn, mtype: str, body: dict[str, Any]) -> None:
        async with conn.lock:
            await conn.ws.send(json.dumps(self.make_env(conn, mtype, body)))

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
        rec = conn.rec
        return self.challenges.issue(
            purpose,
            conn.conn_id,
            server_id=rec.server_id if rec and purpose != "admission" else None,
            model_release_id=model_release_id,
            ttl_ms=ttl_ms,
        )

    @staticmethod
    def challenge_body(conn: BoxConn, ch: IssuedChallenge) -> dict[str, Any]:
        return ch.body(conn.miner.miner_key_id, conn.miner.hotkey)

    # ---- connection handling ----------------------------------------------------------------

    async def _handle(self, ws: ServerConnection) -> None:
        conn = await self._hello(ws)
        if conn is None:
            return
        self._live[conn.session_pubkey] = conn
        try:
            ch = self.issue_challenge(conn, "admission")
            await self.send(conn, "challenge", self.challenge_body(conn, ch))
            async for raw in ws:
                await self._on_frame(conn, raw)
        except ConnectionClosed:
            pass
        except Exception as exc:
            logs.event("connection_error", level=logging.ERROR, error_type=type(exc).__name__)
        finally:
            if self._live.get(conn.session_pubkey) is conn:
                del self._live[conn.session_pubkey]
            await self._disconnected(conn)

    async def _hello(self, ws: ServerConnection) -> BoxConn | None:
        try:
            raw = await asyncio.wait_for(ws.recv(), 10)
            obj = json.loads(raw)
            hello = Hello.model_validate(obj["body"])
            pub = b64url_decode(hello.session_pubkey)
            kex = b64url_decode(hello.kex_pubkey)
            verifier = EnvelopeVerifier(
                load_public_key(pub), BOX_TO_PLATFORM, expected_conn=hello.conn_id
            )
            env = verifier.verify(raw)
            if env.type != "hello":
                raise EnvelopeRejectedError("type_not_allowed")
        except (
            EnvelopeRejectedError,
            ValueError,
            KeyError,
            TypeError,
            ValidationError,
            TimeoutError,
            ConnectionClosed,
        ) as exc:
            self.dropped["hello_" + getattr(exc, "reason", type(exc).__name__)] += 1
            logs.event("hello_dropped", reason=getattr(exc, "reason", type(exc).__name__))
            return None
        miner = self.cfg.miner_by_key(hello.miner_key)
        conn = BoxConn(ws, hello, miner or MinerEntry("", "", ""), pub, kex, verifier)
        if miner is None:
            await self._refuse(conn, "miner_key", "unknown_miner_key")
            return None
        if pub in self._live:
            await self._refuse(conn, "one_line_per_box", "session_already_connected")
            return None
        return conn

    async def _refuse(self, conn: BoxConn, failed: str, reason: str) -> None:
        self.refusals.append(failed)
        logs.event("refused", failed_check=failed, reason=reason)
        with contextlib.suppress(ConnectionClosed):
            await self.send(conn, "refused", {"failed_check": failed, "reason": reason})
            await conn.ws.close(4403, failed)

    async def _on_frame(self, conn: BoxConn, raw: str | bytes) -> None:
        try:
            env = conn.verifier.verify(raw)
        except EnvelopeRejectedError as exc:
            self.dropped[exc.reason] += 1
            logs.event("frame_dropped", reason=exc.reason)
            return
        try:
            body = parse_body(env.type, env.body)
        except (KeyError, ValidationError):
            self.dropped["bad_body"] += 1
            return
        if not conn.admitted and env.type != "evidence":
            self.dropped["not_admitted"] += 1
            return
        rec = conn.rec
        if isinstance(body, Evidence):
            await self._on_evidence(conn, body)
        elif rec is None:
            return
        elif env.type == "heartbeat":
            self._on_heartbeat(rec, env.body)
        elif env.type == "status":
            self._mirror_state(rec, str(env.body.get("state")), "box_status")
            if env.body.get("error_code"):
                self._note_error(rec, str(env.body["error_code"]))
        elif env.type == "error":
            self._on_box_error(rec, env.body)
        elif env.type == "chunk":
            self._on_chunk(rec, env.body)
        elif env.type == "done":
            self._on_done(conn, rec, env.body)
        elif env.type == "ssh_data":
            t = self.ssh_tunnels.get(str(env.body["session_id"]))
            if t is not None:
                t.inbox.put_nowait(b64url_decode(str(env.body["data"])))
        elif env.type == "ssh_close":
            t = self.ssh_tunnels.get(str(env.body["session_id"]))
            if t is not None:
                t.box_closed()
        elif env.type == "ssh_recording":
            self._on_recording(env.body)

    async def _disconnected(self, conn: BoxConn) -> None:
        rec = conn.rec
        if rec is None or rec.conn is not conn:
            return
        rec.conn = None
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

    def _on_heartbeat(self, rec: ServerRec, body: dict[str, Any]) -> None:
        rec.last_heartbeat = time.monotonic()
        rec.last_heartbeat_ms = now_ms()
        rec.beats += 1
        rec.in_flight = int(body.get("load", {}).get("in_flight", 0))
        rec.engine_ready = bool(body.get("engine", {}).get("ready", False))
        if rec.connection == "offline" and rec.conn is not None:
            self._set_connection(rec, "connected", "heartbeat_resumed")
        self._mirror_state(rec, str(body.get("state")), "heartbeat")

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

    async def _verify(
        self, conn: BoxConn, ev: Evidence, server_id: str, manifest: dict[str, Any] | None = None
    ) -> Verdict:
        ch = self.challenges.get(ev.challenge_id)
        verdict = verify_evidence(
            ev,
            ch,
            conn_id=conn.conn_id,
            session_pubkey=conn.session_pubkey,
            kex_pubkey=conn.kex_pubkey,
            miner_key_id=conn.miner.miner_key_id,
            hotkey=conn.miner.hotkey,
            server_id=server_id,
            allow_fake_quotes=self.cfg.allow_fake_quotes,
            require_gpus=self.cfg.require_gpus,
            manifest=manifest,
            expected_compose_hashes=self.cfg.expected_compose_hashes,
        )
        if ch is not None:
            ch.used = True  # single use, whatever the outcome
        return verdict

    async def _dstack_verifier(self, ev: Evidence) -> dict[str, Any] | None:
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

    async def _on_evidence(self, conn: BoxConn, ev: Evidence) -> None:
        server_id = derive_server_id(conn.miner.hotkey, ev)
        if ev.purpose == "admission":
            await self._admit(conn, ev, server_id)
            return
        rec = conn.rec
        if rec is None:
            return
        manifest = self.release.manifest if self.release else None
        verdict = await self._verify(conn, ev, rec.server_id, manifest)
        waiter = self._waiters.pop(ev.challenge_id, None)
        if waiter is not None and not waiter.done():
            waiter.set_result(verdict)
        if ev.purpose == "load_model":
            await self._on_load_model_evidence(conn, rec, ev, verdict)
        elif ev.purpose == "recheck" and waiter is None:
            self._record_recheck(rec, verdict, "unsolicited")

    async def _admit(self, conn: BoxConn, ev: Evidence, server_id: str) -> None:
        verdict = await self._verify(conn, ev, server_id)
        if not verdict.ok:
            assert verdict.failed_check
            logs.event("admission_refused", server_id=server_id, failed_check=verdict.failed_check)
            await self._refuse(conn, verdict.failed_check, verdict.reason)
            return
        old = self.servers.get(server_id)
        if old is not None and old.conn is not None and old.conn is not conn:
            await self._refuse(conn, "one_line_per_box", "server_already_connected")
            return
        verifier = await self._dstack_verifier(ev)
        same_session = old is not None and old.session_pubkey == conn.session_pubkey
        rec = old or ServerRec(server_id, conn.miner, conn.session_pubkey)
        first = old is None
        if first:
            self.servers[server_id] = rec
            self.timeline.add(server_id, "state", None, "hardware_verified", "admitted")
        rec.conn, conn.rec, conn.admitted = conn, rec, True
        rec.session_pubkey = conn.session_pubkey
        rec.host_key = conn.hello.host_key
        rec.admissions += 1
        rec.measurements = verdict.measurements
        rec.gpu_evidence = gpu_evidence_summary(ev)
        if verdict.measurements is not None:
            logs.event("admission_measurements", server_id=server_id, **verdict.measurements)
        rec.last_heartbeat = time.monotonic()
        if not same_session and not first:
            rec.release_id = None  # a fresh boot: nothing loaded yet
            self._set_state(rec, "hardware_verified", "new_session")
        self._set_connection(rec, "connected", "admitted")
        att_id = "att-" + uuid.uuid4().hex[:12]
        self.attestations[att_id] = AttestationRecord(
            attestation_id=att_id,
            session_pubkey=conn.session_pubkey,
            challenge=self.challenges.get(ev.challenge_id).raw,  # type: ignore[union-attr]
            miner_key_id=conn.miner.miner_key_id,
            hotkey=conn.miner.hotkey,
            server_id=ev.server_id,
            model_release_id=ev.model_release_id,
            report_data=bytes.fromhex(ev.report_data),
            verdict="pass",
            admitted_at=now_ms(),
        )
        if verifier is not None:
            self.verifier_results[att_id] = verifier
        rec.attestation_id = att_id
        logs.event("admitted", server_id=server_id, attestation_id=att_id)
        await self.send(
            conn,
            "admitted",
            {
                "server_id": server_id,
                "state": rec.state,
                "attestation_id": att_id,
                "recheck_after_s": None,
                "hotkey": conn.miner.hotkey,
                "miner_key_id": conn.miner.miner_key_id,
            },
        )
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
        await self.send(
            conn,
            "load_model",
            {
                "model_release_id": rel.release_id,
                "manifest": rel.manifest,
                "manifest_sig": rel.manifest_sig,
                "challenge": self.challenge_body(conn, ch),
            },
        )
        return {"server_id": server_id, "release_id": rel.release_id}

    async def _on_load_model_evidence(
        self, conn: BoxConn, rec: ServerRec, ev: Evidence, verdict: Verdict
    ) -> None:
        rel = self.release
        if not verdict.ok or rel is None or ev.model_release_id != rel.release_id:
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
                "wrapped_key": wrap_key(rel.data_key, conn.kex_pubkey, rel.release_id),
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
        self._waiters[ch.challenge_id] = fut
        await self.send(conn, "recheck", self.challenge_body(conn, ch))
        try:
            verdict = await asyncio.wait_for(fut, self.cfg.recheck_window_s)
        except TimeoutError:
            self._waiters.pop(ch.challenge_id, None)
            self._set_connection(rec, "offline", "recheck_timeout")
            return self._record_recheck(rec, None, "no_answer")
        return self._record_recheck(rec, verdict, "answered")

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
        tier: str = "blue",
        client_nonce: str | None = None,
        server_id: str | None = None,
    ) -> AsyncGenerator[dict[str, Any]]:
        """Relay one request. Yields {'kind': chunk|done|error|interrupted, ...} events."""
        rec = self._pick(server_id)
        if rec is None or rec.conn is None:
            yield {"kind": "error", "code": "no_active_box"}
            return
        params = dict(params or {})
        rid = "req-" + uuid.uuid4().hex[:16]
        pending = Pending()
        rec.pending[rid] = pending
        conn = rec.conn
        try:
            await self.send(
                conn,
                "request",
                {
                    "request_id": rid,
                    "model": str(params.pop("model", None) or rec.release_id or "default"),
                    "params": params,
                    "messages": messages,
                    "tier": tier,
                    "client_nonce": client_nonce,
                    "received_at": now_ms(),
                },
            )
            while True:
                try:
                    ev = await asyncio.wait_for(pending.queue.get(), self.cfg.request_timeout_s)
                except TimeoutError:
                    rec.pending.pop(rid, None)
                    self._record_request(rec, rid, pending, "timeout", None, None)
                    yield {"kind": "error", "code": "timeout", "request_id": rid}
                    return
                ev["request_id"] = rid
                yield ev
                if ev["kind"] != "chunk":
                    return
        finally:
            rec.pending.pop(rid, None)

    def _on_chunk(self, rec: ServerRec, body: dict[str, Any]) -> None:
        p = rec.pending.get(str(body.get("request_id")))
        if p is not None:
            p.chunks += 1
            p.queue.put_nowait({"kind": "chunk", "data": body.get("data")})

    def _on_box_error(self, rec: ServerRec, body: dict[str, Any]) -> None:
        code = str(body.get("code"))
        self._note_error(rec, code)
        rid = body.get("request_id")
        p = rec.pending.pop(str(rid), None) if rid is not None else None
        if p is not None:
            self._record_request(rec, str(rid), p, f"error:{code}", None, None)
            p.queue.put_nowait({"kind": "error", "code": code})

    def _on_done(self, conn: BoxConn, rec: ServerRec, body: dict[str, Any]) -> None:
        rid = str(body.get("request_id"))
        p = rec.pending.pop(rid, None)
        if p is None:
            return
        receipt = body.get("receipt")
        res = verify_receipt(
            receipt if isinstance(receipt, dict) else {},
            conn.session_pubkey,
            attestation_lookup=self.attestations.get,
            release_check=lambda r: (
                r.get("server_id") == rec.server_id
                and r.get("request_id") == rid
                and (rec.release_id is None or r.get("model_release_id") == rec.release_id)
            ),
        )
        verify = {"ok": res.ok, "failed_step": res.failed_step}
        outcome = receipt.get("outcome") if isinstance(receipt, dict) else None
        self._record_request(rec, rid, p, str(outcome), verify, receipt)
        p.queue.put_nowait(
            {"kind": "done", "receipt": receipt, "usage": body.get("usage"), "verify": verify}
        )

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
        await self.send(rec.conn, "ssh_open", {"session_id": sid, "cert_hint": None})
        logs.event("ssh_open", server_id=server_id, session_id=sid)
        return tunnel

    def _on_recording(self, body: dict[str, Any]) -> None:
        sid = str(body.get("session_id"))
        r = self.recordings.get(sid)
        if r is None or not _SAFE_ID.fullmatch(sid):
            self.dropped["recording_unknown_session"] += 1
            return
        part = int(body.get("part", -1))
        if part != r.next_part:
            r.gaps += 1
            logs.event("recording_gap", session_id=sid, part=part)
            return
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        with r.path.open("ab") as fh:
            fh.write(b64url_decode(str(body.get("data", ""))))
        r.next_part += 1
        r.final = r.final or bool(body.get("final"))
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
                    "session_key_id": session_key_id(r.session_pubkey),
                    "release_id": r.release_id,
                    "attestation_id": r.attestation_id,
                    "engine_ready": r.engine_ready,
                    "in_flight": r.in_flight,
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
                    msg = {
                        "reason": body.get("reason", "admin"),
                        "deadline_s": int(body.get("deadline_s", 900)),
                    }
                    await self.send(rec.conn, "drain", msg)
                    self._set_state(rec, "draining", "drain")
                else:
                    await self.send(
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
        tier = str(req.headers.get("x-trishool-tier") or body.get("tier") or "blue")
        params = {
            k: v
            for k, v in body.items()
            if k
            not in ("messages", "stream", "tier", "client_nonce", "server_id", "stream_options")
        }
        events = self.chat(
            messages,
            params,
            tier=tier,
            client_nonce=body.get("client_nonce"),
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

        async def emit(obj: Any) -> None:
            data = obj if isinstance(obj, str) else json.dumps(obj)
            req.writer.write(f"data: {data}\n\n".encode())
            await req.writer.drain()

        held: dict[str, Any] | None = None
        async for ev in events:
            kind = ev["kind"]
            if kind == "chunk":
                if held is not None:
                    await emit(held)
                held = ev["data"]
                continue
            if kind == "done":
                last: dict[str, Any] = held if held is not None else {"object": "trishool.receipt"}
                last["trishool_receipt"] = {"receipt": ev["receipt"], "verify": ev["verify"]}
                await emit(last)
            else:
                if held is not None:
                    await emit(held)
                code = "stream_interrupted" if kind == "interrupted" else ev.get("code", "error")
                await emit({"error": {"code": code, "request_id": ev.get("request_id")}})
            held = None
            break
        else:
            if held is not None:
                await emit(held)
        await emit("[DONE]")

    async def _aggregate(self, req: HttpRequest, events: AsyncIterator[dict[str, Any]]) -> None:
        text: list[str] = []
        usage: Any = None
        async for ev in events:
            if ev["kind"] == "chunk":
                d = ev["data"] or {}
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
                        "usage": ev["usage"] or usage,
                        "trishool_receipt": {"receipt": ev["receipt"], "verify": ev["verify"]},
                    },
                )
                return
            else:
                code = "stream_interrupted" if ev["kind"] == "interrupted" else ev.get("code")
                await respond_json(req, 502, {"error": {"code": code}})
                return


__all__ = ["BoxConn", "Platform", "ServerRec", "Timeline", "public_key_bytes"]
