"""In-process fake platform for line tests."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from trishool_miner.agent.attest.fake import fake_quote_report_data
from trishool_miner.agent.weights import wrap_key
from trishool_miner.protocol import binding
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
)
from trishool_miner.protocol.messages import BOX_TO_PLATFORM, Evidence, Hello


def now_ms() -> int:
    return time.time_ns() // 1_000_000


@dataclass
class IssuedChallenge:
    challenge_id: str
    raw: bytes
    expires_at: int
    purpose: str
    server_id: str | None = None
    model_release_id: str | None = None
    used: bool = False

    def body(self, miner_key_id: str, hotkey: str) -> dict[str, Any]:
        return {
            "challenge_id": self.challenge_id,
            "challenge": b64url_encode(self.raw),
            "expires_at": self.expires_at,
            "purpose": self.purpose,
            "server_id": self.server_id,
            "model_release_id": self.model_release_id,
            "miner_key_id": miner_key_id,
            "hotkey": hotkey,
        }


def check_evidence(
    ev: Evidence,
    ch: IssuedChallenge | None,
    session_pubkey: bytes,
    *,
    miner_key_id: str,
    hotkey: str,
    server_id: str | None,
    now: int,
) -> str | None:
    """Platform-side checks on an evidence bundle; returns the failed check name or None."""
    if ch is None:
        return "challenge_unknown"
    if ch.used:
        return "challenge_reused"
    if now > ch.expires_at:
        return "challenge_expired"
    if ev.purpose != ch.purpose:
        return "challenge_purpose"
    if b64url_decode(ev.session_pubkey) != session_pubkey:
        return "session_key"
    if ev.miner_key_id != miner_key_id or ev.hotkey != hotkey:
        return "binding"
    if ch.server_id is not None and ev.server_id != ch.server_id:
        return "server_id"
    if ev.server_id not in (None, server_id):
        return "server_id"
    if ch.model_release_id is not None and ev.model_release_id != ch.model_release_id:
        return "model_release_id"
    rd = binding.report_data(
        ch.raw, session_pubkey, miner_key_id, hotkey, ev.server_id, ev.model_release_id
    )
    if ev.report_data != rd.hex():
        return "report_data"
    try:
        if fake_quote_report_data(ev.cpu.quote) != binding.tdx_report_data(rd):
            return "cpu_report_data"
    except ValueError:
        return "cpu_quote"
    nonce = binding.gpu_nonce_hex(rd)
    for g in ev.gpus:
        if g.evidence.get("nonce") != nonce:
            return "gpu_nonce"
    return None


@dataclass
class PlatConn:
    ws: ServerConnection
    hello: Hello
    session_pubkey: bytes
    verifier: EnvelopeVerifier
    seq: SeqCounter = field(default_factory=SeqCounter)
    received: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    admitted: bool = False

    @property
    def conn_id(self) -> str:
        return self.hello.conn_id

    def of(self, mtype: str) -> list[dict[str, Any]]:
        return [b for t, b in self.received if t == mtype]


class FakePlatform:
    def __init__(
        self,
        control_key: Ed25519PrivateKey | None = None,  # gitleaks:allow
        *,
        miner_key_id: str = "ed25519:minerkey",
        hotkey: str = "5HotKey",
        server_id: str = "srv-1",
        challenge_ttl_ms: int = 60_000,
    ) -> None:
        self.control_key = control_key or Ed25519PrivateKey.generate()
        self.miner_key_id = miner_key_id
        self.hotkey = hotkey
        self.server_id = server_id
        self.challenge_ttl_ms = challenge_ttl_ms
        self.clock: Callable[[], int] = now_ms
        self.challenges: dict[str, IssuedChallenge] = {}
        self.conns: list[PlatConn] = []
        self.refusals: list[str] = []
        self.hello_rejects: list[str] = []
        self.weights_keys: dict[str, bytes] = {}  # release id -> data key
        self.auto_admit = True
        self._server: Server | None = None
        self.port = 0

    # ---- lifecycle --------------------------------------------------------------------------

    @property
    def control_pubkey(self) -> str:
        return public_key_b64(self.control_key)

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/v1/box/connect"

    async def start(self) -> FakePlatform:
        self._server = await serve(self._handle, "127.0.0.1", self.port)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            for c in list(self.conns):
                with contextlib.suppress(Exception):
                    await c.ws.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._server.wait_closed(), 5)
            self._server = None

    async def __aenter__(self) -> FakePlatform:
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    async def drop_connections(self) -> None:
        for c in list(self.conns):
            with contextlib.suppress(Exception):
                await c.ws.close()

    # ---- queries ----------------------------------------------------------------------------

    @property
    def current(self) -> PlatConn:
        return self.conns[-1]

    async def wait_for(self, pred: Callable[[], bool], timeout: float = 10.0) -> None:  # noqa: ASYNC109
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return
            await asyncio.sleep(0.01)
        raise AssertionError("timeout waiting for condition")

    async def wait_admitted(self, n: int = 1, timeout: float = 10.0) -> PlatConn:  # noqa: ASYNC109
        await self.wait_for(lambda: sum(c.admitted for c in self.conns) >= n, timeout)
        return [c for c in self.conns if c.admitted][n - 1]

    # ---- sending ----------------------------------------------------------------------------

    def make_env(
        self,
        conn: PlatConn,
        mtype: str,
        body: dict[str, Any],
        *,
        seq: int | None = None,
        conn_id: str | None = None,
        key: Ed25519PrivateKey | None = None,  # gitleaks:allow
        sign: bool = True,
    ) -> dict[str, Any]:
        env = sign_envelope(
            mtype,
            conn.seq.next() if seq is None else seq,
            body,
            key or self.control_key,
            conn=conn_id if conn_id is not None else conn.conn_id,
        )
        if not sign:
            del env["sig"]
        return env

    async def send(self, conn: PlatConn, mtype: str, body: dict[str, Any], **kw: Any) -> None:
        await conn.ws.send(json.dumps(self.make_env(conn, mtype, body, **kw)))

    async def send_env(self, conn: PlatConn, env: dict[str, Any]) -> None:
        await conn.ws.send(json.dumps(env))

    def issue(
        self,
        purpose: str = "admission",
        *,
        model_release_id: str | None = None,
        ttl_ms: int | None = None,
    ) -> IssuedChallenge:
        ch = IssuedChallenge(
            challenge_id=b64url_encode(os.urandom(8)),
            raw=os.urandom(32),
            expires_at=self.clock() + (self.challenge_ttl_ms if ttl_ms is None else ttl_ms),
            purpose=purpose,
            server_id=self.server_id if purpose != "admission" else None,
            model_release_id=model_release_id,
        )
        self.challenges[ch.challenge_id] = ch
        return ch

    async def send_challenge(
        self, conn: PlatConn, purpose: str = "admission", **kw: Any
    ) -> IssuedChallenge:
        ch = self.issue(purpose, **kw)
        await self.send(conn, "recheck" if purpose == "recheck" else "challenge", self.body(ch))
        return ch

    def body(self, ch: IssuedChallenge) -> dict[str, Any]:
        return ch.body(self.miner_key_id, self.hotkey)

    # ---- connection handling ----------------------------------------------------------------

    async def _handle(self, ws: ServerConnection) -> None:
        try:
            raw = await asyncio.wait_for(ws.recv(), 10)
            obj = json.loads(raw)
            hello = Hello.model_validate(obj["body"])
            pub = b64url_decode(hello.session_pubkey)
            verifier = EnvelopeVerifier(
                load_public_key(pub), BOX_TO_PLATFORM, expected_conn=hello.conn_id
            )
            env = verifier.verify(raw)
            if env.type != "hello":
                raise EnvelopeRejectedError("type_not_allowed")
        except (EnvelopeRejectedError, ValueError, KeyError, TimeoutError, ConnectionClosed) as exc:
            self.hello_rejects.append(getattr(exc, "reason", type(exc).__name__))
            return
        conn = PlatConn(ws, hello, pub, verifier)
        conn.received.append(("hello", env.body))
        self.conns.append(conn)
        if self.auto_admit:
            await self.send_challenge(conn)
        try:
            async for raw in ws:
                try:
                    env = conn.verifier.verify(raw)
                except EnvelopeRejectedError as exc:
                    conn.rejected.append(exc.reason)
                    continue
                conn.received.append((env.type, env.body))
                if env.type == "evidence":
                    await self._on_evidence(conn, env.body)
        except ConnectionClosed:
            pass

    async def _on_evidence(self, conn: PlatConn, body: dict[str, Any]) -> None:
        ev = Evidence.model_validate(body)
        ch = self.challenges.get(ev.challenge_id)
        failed = check_evidence(
            ev,
            ch,
            conn.session_pubkey,
            miner_key_id=self.miner_key_id,
            hotkey=self.hotkey,
            server_id=self.server_id,
            now=self.clock(),
        )
        if failed is None:
            assert ch is not None
            ch.used = True
        if ev.purpose == "admission":
            if failed is not None:
                self.refusals.append(failed)
                await self.send(conn, "refused", {"failed_check": failed, "reason": failed})
                return
            conn.admitted = True
            await self.send(
                conn,
                "admitted",
                {
                    "server_id": self.server_id,
                    "state": "hardware_verified",
                    "attestation_id": f"att-{len(self.conns)}",
                    "recheck_after_s": None,
                    "hotkey": self.hotkey,
                    "miner_key_id": self.miner_key_id,
                },
            )
        elif ev.purpose == "load_model" and failed is None:
            rid = ev.model_release_id
            if rid in self.weights_keys:
                await self.send(
                    conn,
                    "weights_key",
                    {
                        "model_release_id": rid,
                        "wrapped_key": wrap_key(
                            self.weights_keys[rid], b64url_decode(ev.kex_pubkey), rid
                        ),
                    },
                )
        elif failed is not None:
            self.refusals.append(failed)
