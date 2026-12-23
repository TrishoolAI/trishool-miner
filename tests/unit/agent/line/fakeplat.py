"""In-process fake platform for line tests: the platform half of docs/box_protocol_v1.md,
small enough to read, with hooks to send forged or out-of-order frames."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from devplatform.admission import (
    ChallengeStore,
    IssuedChallenge,
    Verdict,
    check_challenge,
    verify_evidence,
)
from trishool_miner.agent.weights import wrap_key, wrap_ticket, wrap_urls
from trishool_miner.protocol import binding, linecrypt, messages, orders, signing
from trishool_miner.protocol.errors import ProtocolError
from trishool_miner.protocol.linecrypt import FLAG_COMPRESSED, LineCryptoError
from trishool_miner.protocol.messages import OPERATOR_ATTESTED_FORMAT
from trishool_miner.protocol.objects import EvidenceObject


def now_ms() -> int:
    return time.time_ns() // 1_000_000


@dataclass
class PlatConn:
    ws: ServerConnection
    hello: dict[str, Any]
    session_pubkey: bytes
    line_key: Ed25519PrivateKey = field(  # gitleaks:allow
        default_factory=Ed25519PrivateKey.generate
    )
    out_seq: int = 0
    in_seq: int = 0
    received: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    seqs: list[int] = field(default_factory=list)  # `seq` of every frame accepted from the box
    rejected: list[str] = field(default_factory=list)
    admitted: bool = False
    encrypted: bool = False
    line_keys: linecrypt.LineKeys | None = None
    in_msg: int = 0
    out_msg: int = 0
    outbound: list[bytes] = field(default_factory=list)
    wire_flags: list[tuple[str, int]] = field(default_factory=list)

    @property
    def session_key(self) -> str:
        return signing.to_text(self.session_pubkey)

    @property
    def declared(self) -> dict[str, Any]:
        return self.hello["declared"]

    def of(self, mtype: str) -> list[dict[str, Any]]:
        return [b for t, b in self.received if t == mtype]


class FakePlatform:
    def __init__(
        self,
        control_key: Ed25519PrivateKey | None = None,  # gitleaks:allow
        *,
        server_id: str = "srv-1",
        heartbeat_s: int = 1,
        challenge_ttl_ms: int = 60_000,
        encrypted: bool = False,
        compress_answers: bool | None = None,
    ) -> None:
        self.control_key = control_key or Ed25519PrivateKey.generate()
        self.server_id = server_id
        self.heartbeat_s = heartbeat_s
        self.encrypted = encrypted
        self.compress_answers = compress_answers
        self.challenges = ChallengeStore(challenge_ttl_ms)
        self.conns: list[PlatConn] = []
        self.refusals: list[str] = []
        self.hello_rejects: list[str] = []
        self.sessions: set[bytes] = set()  # sessions that proved themselves once
        self.weights_keys: dict[str, bytes] = {}  # release id -> data key
        # Private Hugging Face releases: release id -> the OIDC tickets to hand out, in order
        # (the first after the load's evidence, the next on each `hf_ticket_request`).
        self.hf_tickets: dict[str, list[str]] = {}
        # Signed ciphertext links: release id -> a function giving a fresh {path: url} set, sent
        # with `weights_key` and again on each `weights_urls_request`.
        self.signed_links: dict[str, Callable[[], dict[str, str]]] = {}
        # Re-asks: with grant_proof, answer each with `grant_challenge` and grant only after a
        # passing proof for that nonce; with grant_refusal, answer `grant_refused` with that code.
        self.grant_proof = False
        # Extra fields for the join challenge (e.g. switch_evidence).
        self.challenge_extra: dict[str, Any] = {}
        self.grant_refusal: str | None = None
        self.grant_proofs: list[str] = []  # nonces of the grant proofs that passed
        self.ignore_reasks = 0  # an outage: this many re-asks get no answer at all
        self.reask_times: list[float] = []  # monotonic time of each re-ask
        self.links_without_expiry = False  # a broken platform: urls without urls_expires_at
        self.verdicts: list[Verdict] = []
        self.auto_admit = True
        # A slow hub: with admit_hold set, the hub has the box's evidence (admit_waiting is set)
        # and waits for admit_hold before it sends `admitted`.
        self.admit_hold: asyncio.Event | None = None
        self.admit_waiting = asyncio.Event()
        self.refuse_with: str | None = None  # refuse every admission with this code
        self.close_code: int | None = None  # close every line with this code after `hello`
        self.throttle_s: int | None = None  # answer every dial with 429 and this Retry-After
        self.attempts: list[float] = []  # monotonic time of every dial
        self._server: Server | None = None
        self.port = 0

    # ---- lifecycle --------------------------------------------------------------------------

    @property
    def control_pubkey(self) -> str:
        return signing.public_key_text(self.control_key)

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/v1/box/connect"

    async def start(self) -> FakePlatform:
        self._server = await serve(
            self._handle, "127.0.0.1", self.port, process_request=self._process_request
        )
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def _process_request(self, conn: ServerConnection, request: Any) -> Any:
        self.attempts.append(time.monotonic())
        if self.throttle_s is None:
            return None
        response = conn.respond(HTTPStatus.TOO_MANY_REQUESTS, "slow down\n")
        response.headers["Retry-After"] = str(self.throttle_s)
        return response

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
        key: Ed25519PrivateKey | None = None,  # gitleaks:allow
        sign: bool = True,
    ) -> dict[str, Any]:
        """A frame signed as the spec says (control key, else the line key) unless overridden."""
        if seq is None:
            conn.out_seq += 1
            seq = conn.out_seq
        if key is None and conn.encrypted and messages.signing_role(mtype, "platform") != "control":
            return {"v": messages.VERSION, "type": mtype, "seq": seq, "body": body, "sig": ""}
        if key is None:
            control = messages.signing_role(mtype, "platform") == "control"
            key = self.control_key if control else conn.line_key
        env = {"v": messages.VERSION, "type": mtype, "seq": seq, "body": body}
        return signing.sign(key, env) if sign else env | {"sig": ""}

    async def send(
        self, conn: PlatConn, mtype: str, body: dict[str, Any], *, compress: bool = False, **kw: Any
    ) -> None:
        env = self.make_env(conn, mtype, body, **kw)
        raw = messages.encode(env)
        if conn.encrypted and conn.line_keys is not None:
            conn.out_msg += 1
            frame = linecrypt.seal(
                conn.line_keys.hub_to_box(), conn.out_msg, raw, compress=compress
            )
            conn.outbound.append(frame)
            await conn.ws.send(frame)
            return
        await conn.ws.send(raw.decode())

    async def send_bytes(self, conn: PlatConn, data: bytes) -> None:
        await conn.ws.send(data)

    async def send_payload(self, conn: PlatConn, raw: bytes) -> None:
        """Any bytes as one message: sealed on an encrypted line (so they pass the line crypto
        and reach the parser), else one text frame."""
        if conn.encrypted and conn.line_keys is not None:
            conn.out_msg += 1
            frame = linecrypt.seal(conn.line_keys.hub_to_box(), conn.out_msg, raw, compress=False)
            await conn.ws.send(frame)
            return
        await conn.ws.send(raw.decode("utf-8", "replace"))

    async def send_env(self, conn: PlatConn, env: dict[str, Any]) -> None:
        await conn.ws.send(json.dumps(env))

    def order_body(
        self, conn: PlatConn, action: str, args: dict[str, Any], **over: Any
    ) -> dict[str, Any]:
        return {
            "order_id": "ord-" + uuid.uuid4().hex[:12],
            "action": action,
            "args": args,
            "to": conn.session_key,
            "expires_at": now_ms() + orders.ORDER_TTL_MS - 5_000,
        } | over

    async def order(
        self, conn: PlatConn, action: str, args: dict[str, Any], **over: Any
    ) -> dict[str, Any]:
        body = self.order_body(conn, action, args, **over)
        await self.send(conn, "order", body)
        return body

    def issue(
        self, conn: PlatConn, purpose: str = "recheck", *, model_release_id: str | None = None
    ) -> IssuedChallenge:
        return self.challenges.issue(
            purpose, conn.session_pubkey, model_release_id=model_release_id
        )

    async def recheck(self, conn: PlatConn, **over: Any) -> tuple[IssuedChallenge, dict[str, Any]]:
        ch = self.issue(conn)
        return ch, await self.order(conn, "recheck", {"nonce": ch.nonce}, **over)

    def result_of(self, conn: PlatConn, order_id: str) -> dict[str, Any] | None:
        return next((b for b in conn.of("order_result") if b["order_id"] == order_id), None)

    # ---- connection handling ----------------------------------------------------------------

    async def _handle(self, ws: ServerConnection) -> None:
        try:
            raw = await asyncio.wait_for(ws.recv(), 10)
            env = messages.parse(raw, sender="box")
            if env.type != "hello":
                raise ProtocolError("unexpected_type")
            signing.verify(env.body["session_key"], env.raw)
            pub = signing.from_text(env.body["session_key"])
        except (ProtocolError, TimeoutError, ConnectionClosed) as exc:
            self.hello_rejects.append(getattr(exc, "code", type(exc).__name__))
            return
        conn = PlatConn(ws, env.body, pub, in_seq=env.seq)
        conn.received.append(("hello", env.body))
        conn.seqs.append(env.seq)
        self.conns.append(conn)
        if self.close_code is not None:
            await ws.close(self.close_code, "bad_key")
            return
        if self.auto_admit:
            ch = self.challenges.issue("admission", pub)
            await self.send(conn, "challenge", {**ch.body(), **self.challenge_extra})
        try:
            async for raw in ws:
                flags = 0
                try:
                    if conn.encrypted:
                        flags, raw = self._unwrap(conn, raw)
                    env = messages.parse(raw, sender="box")
                    signing.verify(conn.hello["session_key"], env.raw)
                    if env.seq <= conn.in_seq:
                        raise ProtocolError("out_of_order")
                except LineCryptoError as exc:
                    conn.rejected.append(exc.code)
                    await ws.close(4400, exc.code)
                    return
                except ProtocolError as exc:
                    conn.rejected.append(exc.code)
                    continue
                conn.in_seq = env.seq
                conn.seqs.append(env.seq)
                conn.received.append((env.type, env.body))
                if conn.encrypted:
                    conn.wire_flags.append((env.type, flags))
                if env.type == "evidence":
                    await self._on_evidence(conn, env.body)
                elif env.type in ("hf_ticket_request", "weights_urls_request"):
                    await self._on_reask(conn, env.body["model_release_id"])
        except ConnectionClosed:
            pass
        finally:
            if conn.line_keys is not None:
                conn.line_keys.forget()
                conn.line_keys = None

    async def _refuse(self, conn: PlatConn, code: str) -> None:
        self.refusals.append(code)
        await self.send(conn, "refused", {"code": code})
        await conn.ws.close(4403, code)

    async def _on_evidence(self, conn: PlatConn, body: dict[str, Any]) -> None:
        nonce, raw = body["nonce"], body["evidence"]
        ch = self.challenges.get(nonce)
        if not conn.admitted:
            await self._admit(conn, nonce, raw, ch)
            return
        if ch is None or not raw:
            return
        verdict = self._verify(conn, raw, ch)
        model_release_id = raw.get("model_release_id")
        self.verdicts.append(verdict)
        ch.used = True
        if verdict.ok and ch.purpose == "grant" and model_release_id is not None:
            self.grant_proofs.append(nonce)
            await self._grant(conn, model_release_id)
        elif verdict.ok and ch.purpose == "load_model" and model_release_id in self.hf_tickets:
            await self._send_ticket(conn, model_release_id)
        elif verdict.ok and ch.purpose == "load_model" and model_release_id in self.weights_keys:
            rid = model_release_id
            assert rid is not None
            kex = signing.from_text(conn.declared["kex_key"])
            body = {"model_release_id": rid, **wrap_key(self.weights_keys[rid], kex, rid)}
            if rid in self.signed_links:
                body["urls"] = wrap_urls(self.signed_links[rid](), kex, rid)
                if not self.links_without_expiry:
                    body["urls_expires_at"] = now_ms() + 3_600_000
            await self.send(conn, "weights_key", body)
        elif not verdict.ok:
            self.refusals.append(verdict.failed_check or "")

    @staticmethod
    def _verify(conn: PlatConn, raw: dict[str, Any], ch: IssuedChallenge | None) -> Verdict:
        """TDX evidence through the dev platform's checks; an operator-attested box's statement
        by what the real platform checks first: the challenge, the box key's signature, and
        report_data binding the nonce, this session and the release."""
        if raw.get("format") != OPERATOR_ATTESTED_FORMAT:
            return verify_evidence(
                EvidenceObject.model_validate(raw),
                ch,
                session_pubkey=conn.session_pubkey,
                require_gpus=False,
                binding_level=conn.declared.get("binding", 1),
            )
        refusal = check_challenge(ch, conn.session_pubkey)
        if refusal is not None:
            return refusal
        assert ch is not None
        statement = raw.get("operator_attestation") or {}
        try:
            signing.verify(statement["box_key"], statement)
        except (KeyError, ValueError, ProtocolError):
            return Verdict("operator_statement")
        want = binding.report_data(ch.nonce, conn.session_pubkey, raw.get("model_release_id"))
        if statement.get("report_data") != want.hex() or raw.get("report_data") != want.hex():
            return Verdict("report_data")
        return Verdict(None)

    async def _on_reask(self, conn: PlatConn, rid: str) -> None:
        self.reask_times.append(time.monotonic())
        if self.ignore_reasks > 0:
            self.ignore_reasks -= 1
        elif self.grant_refusal is not None:
            body = {"model_release_id": rid, "code": self.grant_refusal}
            await self.send(conn, "grant_refused", body)
        elif self.grant_proof:
            ch = self.issue(conn, "grant", model_release_id=rid)
            body = {"model_release_id": rid, "nonce": ch.nonce, "expires_at": ch.expires_at}
            await self.send(conn, "grant_challenge", body)
        else:
            await self._grant(conn, rid)

    async def _grant(self, conn: PlatConn, rid: str) -> None:
        if rid in self.hf_tickets:
            await self._send_ticket(conn, rid)
        else:
            await self._send_links(conn, rid)

    async def _send_links(self, conn: PlatConn, rid: str) -> None:
        if rid not in self.signed_links:
            return
        kex = signing.from_text(conn.declared["kex_key"])
        await self.send(
            conn,
            "weights_urls",
            {
                "model_release_id": rid,
                "urls": wrap_urls(self.signed_links[rid](), kex, rid),
                "expires_at": now_ms() + 3_600_000,
            },
        )

    async def _send_ticket(self, conn: PlatConn, rid: str) -> None:
        queue = self.hf_tickets.get(rid)
        if not queue:
            return
        kex = signing.from_text(conn.declared["kex_key"])
        await self.send(
            conn,
            "hf_ticket",
            {
                "model_release_id": rid,
                "ticket": wrap_ticket(queue.pop(0), kex, rid),
                "expires_at": now_ms() + 300_000,
            },
        )

    async def _admit(
        self, conn: PlatConn, nonce: str, raw: dict[str, Any], ch: IssuedChallenge | None
    ) -> None:
        if self.refuse_with is not None:
            await self._refuse(conn, self.refuse_with)
            return
        if raw:
            verdict = self._verify(conn, raw, ch)
        elif conn.session_pubkey in self.sessions:  # same session: nonce and signature only
            verdict = check_challenge(ch, conn.session_pubkey) or Verdict(None)
        else:
            verdict = Verdict("evidence_required")
        if ch is not None:
            ch.used = True
        self.verdicts.append(verdict)
        if not verdict.ok:
            await self._refuse(conn, verdict.failed_check or "refused")
            return
        self.sessions.add(conn.session_pubkey)
        if self.admit_hold is not None:
            self.admit_waiting.set()
            await self.admit_hold.wait()
        conn.admitted = True
        body: dict[str, Any] = {
            "server_id": self.server_id,
            "heartbeat_s": self.heartbeat_s,
            "nonce": nonce,
        }
        if self.encrypted:
            box_pub = signing.from_text(conn.declared["kex_key"])
            line_kex, keys = linecrypt.hub_line_keys(box_pub)
            conn.line_keys = keys
            body["line_kex"] = signing.to_text(line_kex)
            body["enc"] = "aes-256-gcm"
            if self.compress_answers is not None:
                body["compress_answers"] = self.compress_answers
        else:
            body["line_key"] = signing.public_key_text(conn.line_key)
            body["enc"] = "none"
        await self.send(conn, "admitted", body)
        conn.encrypted = self.encrypted

    def _unwrap(self, conn: PlatConn, raw: str | bytes) -> tuple[int, bytes]:
        if conn.line_keys is None or not isinstance(raw, bytes | bytearray):
            raise LineCryptoError("bad_header")
        flags, payload = linecrypt.open_payload(
            conn.line_keys.box_to_hub(), conn.in_msg + 1, bytes(raw)
        )
        if flags & FLAG_COMPRESSED:
            payload = linecrypt.inflate_raw(payload)
        conn.in_msg += 1
        return flags, payload
