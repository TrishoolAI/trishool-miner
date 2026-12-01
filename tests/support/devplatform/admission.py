"""Admission-lite: single-use challenges and the evidence checks the real platform will do.

Checks here: challenge (known, unused, unexpired, purpose, this connection), bindings, report_data
recomputation, quote report_data (FakeDstack quote or real TDX v4/v5 layout), GPU nonces, weight
hashes against the release manifest. For real TDX quotes with a list event_log: RTMR3 replay equals
the quoted RTMR3, dstack runtime event digests, optional compose-hash allow-list. NOT checked (needs
Intel PCS / NRAS): quote signature chain, MRTD value, GPU certificate chains.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from typing import Any

from devplatform import tdx
from trishool_miner.agent.attest.fake import fake_quote_report_data
from trishool_miner.protocol import binding
from trishool_miner.protocol.keys import b64url_decode, b64url_encode
from trishool_miner.protocol.messages import Evidence

TDX_TEE_TYPE = 0x81
TD_REPORT_DATA_OFFSET = 520  # inside the 584-byte TD report body
TD_REPORT_DATA_LEN = 64
QUOTE_HEADER_LEN = 48


def now_ms() -> int:
    return time.time_ns() // 1_000_000


@dataclass
class IssuedChallenge:
    challenge_id: str
    raw: bytes
    expires_at: int
    purpose: str
    conn_id: str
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


class ChallengeStore:
    """In-memory stand-in for the Redis store: 32 random bytes, TTL, single use, per connection."""

    def __init__(self, ttl_ms: int = 60_000) -> None:
        self.ttl_ms = ttl_ms
        self._items: dict[str, IssuedChallenge] = {}

    def issue(
        self,
        purpose: str,
        conn_id: str,
        *,
        server_id: str | None = None,
        model_release_id: str | None = None,
        ttl_ms: int | None = None,
    ) -> IssuedChallenge:
        self._prune()
        ch = IssuedChallenge(
            challenge_id=b64url_encode(os.urandom(8)),
            raw=os.urandom(32),
            expires_at=now_ms() + (self.ttl_ms if ttl_ms is None else ttl_ms),
            purpose=purpose,
            conn_id=conn_id,
            server_id=server_id,
            model_release_id=model_release_id,
        )
        self._items[ch.challenge_id] = ch
        return ch

    def get(self, challenge_id: str) -> IssuedChallenge | None:
        return self._items.get(challenge_id)

    def _prune(self) -> None:
        cutoff = now_ms() - 10 * 60_000
        for k in [k for k, v in self._items.items() if v.expires_at < cutoff]:
            del self._items[k]


@dataclass
class Verdict:
    failed_check: str | None = None
    reason: str = ""
    quote_kind: str = ""  # 'fake' | 'tdx'
    measurements: dict[str, Any] | None = None  # real TDX quotes with an event log only

    @property
    def ok(self) -> bool:
        return self.failed_check is None


def tdx_quote_report_data(quote: bytes) -> bytes:
    """report_data (64 bytes) of a TDX quote v4 or v5. Raises ValueError if not parseable.

    v4: header(48) | TD report body(584). v5: header(48) | body type u16 | body size u32 | body;
    in both, report_data is the last 64 bytes of the first 584 body bytes (body offset 520).
    """
    if len(quote) < QUOTE_HEADER_LEN:
        raise ValueError("quote too short")
    version = int.from_bytes(quote[0:2], "little")
    tee_type = int.from_bytes(quote[4:8], "little")
    if tee_type != TDX_TEE_TYPE:
        raise ValueError("not a TDX quote")
    if version == 4:
        body = QUOTE_HEADER_LEN
    elif version == 5:
        body = QUOTE_HEADER_LEN + 6
    else:
        raise ValueError(f"unsupported quote version {version}")
    start = body + TD_REPORT_DATA_OFFSET
    if len(quote) < start + TD_REPORT_DATA_LEN:
        raise ValueError("quote too short")
    return quote[start : start + TD_REPORT_DATA_LEN]


def quote_report_data(quote_hex: str, allow_fake: bool) -> tuple[bytes, str]:
    raw = bytes.fromhex(quote_hex)
    if raw.startswith(b"FAKEQUOTE"):
        if not allow_fake:
            raise ValueError("fake quote not allowed")
        return fake_quote_report_data(quote_hex), "fake"
    return tdx_quote_report_data(raw), "tdx"


def _text_or_hex(payload_hex: str) -> str:
    raw = bytes.fromhex(payload_hex)
    try:
        return raw.decode()
    except UnicodeDecodeError:
        return payload_hex


def check_measurements(
    raw_quote: bytes, event_log: list[Any], expected_compose_hashes: list[str]
) -> tuple[dict[str, Any] | None, Verdict | None]:
    """Replay RTMR3 and check runtime event digests; returns (measurements, refusal)."""
    events = [e for e in event_log if isinstance(e, dict)]
    rtmr3 = tdx.quote_rtmrs(raw_quote)[3]
    if tdx.replay_rtmr(events, 3) != rtmr3:
        return None, Verdict("rtmr3_mismatch", "replay_differs_from_quote", "tdx")
    rt_type = tdx.DSTACK_RUNTIME_EVENT_TYPE
    runtime = [e for e in events if e.get("imr") == 3 and e.get("event_type") == rt_type]
    if not all(tdx.event_digest_ok(e) for e in runtime):
        return None, Verdict("event_digest_mismatch", "runtime_event_digest", "tdx")
    m = tdx.runtime_measurements(events)
    compose = m.get("compose-hash")
    allowed = [h.lower() for h in expected_compose_hashes]
    if allowed and compose not in allowed:
        return None, Verdict("compose_hash_not_allowed", compose or "missing", "tdx")
    kp = m.get("key-provider")
    return {
        "compose_hash": compose,
        "rtmr3_verified": True,
        "mrtd": tdx.quote_mrtd(raw_quote).hex(),
        "os_image_hash": m.get("os-image-hash"),
        "app_id": m.get("app-id"),
        "instance_id": m.get("instance-id"),
        "key_provider": _text_or_hex(kp) if kp is not None else None,
        "system_ready": "system-ready" in m,
    }, None


def derive_server_id(hotkey: str, ev: Evidence) -> str:
    """Deterministic: survives reboots (new session key) because it uses only hardware identity.

    GPU UUIDs from the inventory when present, else identifiers in the GPU evidence entries
    (uuid / serial / certificate), else the GPU count.
    """
    ids = sorted(i.uuid for i in ev.gpu_inventory if i.uuid)
    if not ids:
        for g in ev.gpus:
            e = g.evidence
            ident = e.get("uuid") or e.get("serial") or e.get("certificate") or g.index
            ids.append(str(ident))
        ids.sort()
    blob = json.dumps([hotkey, ids], separators=(",", ":")).encode()
    return "srv-" + hashlib.sha256(blob).hexdigest()[:16]


def _gpu_nonces(evidence: dict[str, Any]) -> list[str]:
    found = [evidence.get("nonce")]
    parsed = evidence.get("evidence_json")
    for item in parsed if isinstance(parsed, list) else [parsed]:
        if isinstance(item, dict):
            found.append(item.get("nonce"))
    return [str(n) for n in found if n is not None]


def _gpu_nonce_check(ev: Evidence, nonce_hex: str, require: bool) -> str | None:
    """None when the GPU evidence is bound to the nonce, else "missing" or "mismatch"."""
    expected = nonce_hex.lower()
    missing = False
    for g in ev.gpus:
        nonces = _gpu_nonces(g.evidence)
        if any(n.lower() != expected for n in nonces):
            return "mismatch"
        missing = missing or not nonces
    raw_nonce = (ev.gpu_raw or {}).get("nonce")
    if raw_nonce is not None and str(raw_nonce).lower() != expected:
        return "mismatch"
    return "missing" if require and missing else None


def verify_evidence(
    ev: Evidence,
    ch: IssuedChallenge | None,
    *,
    conn_id: str,
    session_pubkey: bytes,
    kex_pubkey: bytes,
    miner_key_id: str,
    hotkey: str,
    server_id: str,
    allow_fake_quotes: bool = True,
    require_gpus: bool = True,
    manifest: dict[str, Any] | None = None,
    expected_compose_hashes: list[str] | None = None,
) -> Verdict:
    """Platform-side checks on one evidence bundle. The caller marks the challenge used."""
    if ch is None:
        return Verdict("challenge", "unknown")
    if ch.used:
        return Verdict("challenge", "reused")
    if now_ms() > ch.expires_at:
        return Verdict("challenge", "expired")
    if ev.purpose != ch.purpose or ch.conn_id != conn_id:
        return Verdict("challenge", "wrong_purpose_or_connection")
    try:
        if b64url_decode(ev.session_pubkey) != session_pubkey:
            return Verdict("session_key", "differs_from_hello")
        if b64url_decode(ev.kex_pubkey) != kex_pubkey:
            return Verdict("kex_key", "differs_from_hello")
    except ValueError:
        return Verdict("session_key", "bad_encoding")
    if ev.miner_key_id != miner_key_id or ev.hotkey != hotkey:
        return Verdict("binding", "miner_key_or_hotkey")
    if ev.server_id not in (None, server_id):
        return Verdict("server_id", "not_this_box")
    if ch.server_id is not None and ev.server_id != ch.server_id:
        return Verdict("server_id", "challenge_server_id")
    if ch.model_release_id is not None and ev.model_release_id != ch.model_release_id:
        return Verdict("model_release_id", "not_the_requested_release")
    try:
        rd = binding.report_data(
            ch.raw, session_pubkey, miner_key_id, hotkey, ev.server_id, ev.model_release_id
        )
    except ValueError:
        return Verdict("report_data", "bad_inputs")
    if ev.report_data != rd.hex():
        return Verdict("report_data", "mismatch")
    try:
        qrd, kind = quote_report_data(ev.cpu.quote, allow_fake_quotes)
    except ValueError as exc:
        return Verdict("cpu_quote", str(exc))
    expected = binding.tdx_report_data(rd)
    if qrd != expected:
        return Verdict("cpu_report_data", "quote_does_not_contain_report_data", kind)
    if require_gpus and not ev.gpus:
        return Verdict("gpu_evidence", "missing", kind)
    gpu_nonce = _gpu_nonce_check(ev, binding.gpu_nonce_hex(rd), require_gpus)
    if gpu_nonce is not None:
        return Verdict("gpu_nonce", gpu_nonce, kind)
    measurements = None
    if kind == "tdx" and isinstance(ev.cpu.event_log, list):
        measurements, refusal = check_measurements(
            bytes.fromhex(ev.cpu.quote), ev.cpu.event_log, expected_compose_hashes or []
        )
        if refusal is not None:
            return refusal
    if manifest is not None and ev.purpose != "admission" and ev.weight_hashes.files:
        pins = {f["path"]: f["sha256"] for f in manifest.get("files", [])}
        if any(pins.get(p) != h for p, h in ev.weight_hashes.files.items()):
            return Verdict("weights", "hash_not_pinned", kind)
    return Verdict(None, "", kind, measurements)
