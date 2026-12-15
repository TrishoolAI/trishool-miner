"""Admission-lite: single-use challenges and the evidence checks the real platform will do.

Checks here: challenge (known, unused, unexpired, purpose, this session), report_data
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
from trishool_miner.protocol import binding, signing
from trishool_miner.protocol.objects import EvidenceObject

TDX_TEE_TYPE = 0x81
TD_REPORT_DATA_OFFSET = 520  # inside the 584-byte TD report body
TD_REPORT_DATA_LEN = 64
QUOTE_HEADER_LEN = 48


def now_ms() -> int:
    return time.time_ns() // 1_000_000


@dataclass
class IssuedChallenge:
    nonce: str
    expires_at: int
    purpose: str  # 'admission' | 'load_model' | 'recheck' (platform-side bookkeeping only)
    session_pubkey: bytes
    model_release_id: str | None = None
    used: bool = False

    def body(self) -> dict[str, Any]:
        return {"nonce": self.nonce, "expires_at": self.expires_at}


class ChallengeStore:
    """In-memory stand-in for the Redis store: random nonce, TTL, single use, per session."""

    def __init__(self, ttl_ms: int = 60_000) -> None:
        self.ttl_ms = ttl_ms
        self._items: dict[str, IssuedChallenge] = {}

    def issue(
        self,
        purpose: str,
        session_pubkey: bytes,
        *,
        model_release_id: str | None = None,
        ttl_ms: int | None = None,
    ) -> IssuedChallenge:
        self._prune()
        ch = IssuedChallenge(
            nonce=signing.to_text(os.urandom(32)),
            expires_at=now_ms() + (self.ttl_ms if ttl_ms is None else ttl_ms),
            purpose=purpose,
            session_pubkey=session_pubkey,
            model_release_id=model_release_id,
        )
        self._items[ch.nonce] = ch
        return ch

    def get(self, nonce: str) -> IssuedChallenge | None:
        return self._items.get(nonce)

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


def derive_server_id(hotkey: str, ev: EvidenceObject) -> str:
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


BOOT_GPU_FORMAT = "nvidia-nvattest-boottime-json-v1"


def boot_gpu_record(ev: EvidenceObject) -> bytes | None:
    """The exact bytes nvattest wrote at boot, from the box's boottime_gpu_evidence."""
    if ev.boot_gpu_evidence is None:
        return None
    try:
        bundles = json.loads(ev.boot_gpu_evidence)
        (bundle,) = bundles
        if bundle.get("vendor") != "nvidia" or bundle.get("format") != BOOT_GPU_FORMAT:
            return None
        return bytes.fromhex(bundle["evidence"])
    except (ValueError, TypeError, AttributeError, KeyError):
        return None


def _boot_gpu_check(ev: EvidenceObject, kind: str) -> str | None:
    """None when the boot GPU record is there, every GPU passed, and (on a real TDX quote)
    its sha256 is the measured `gpu-attestation` event; else why not."""
    record = boot_gpu_record(ev)
    if record is None:
        return "missing"
    try:
        claims = json.loads(record)["claims"]
    except (ValueError, TypeError, KeyError):
        return "bad_record"
    if not claims or any(c.get("measres") != "success" for c in claims):
        return "gpu_failed"
    if ev.gpu_inventory and len(claims) != len(ev.gpu_inventory):
        return "count_mismatch"
    if kind == "tdx" and isinstance(ev.cpu.event_log, list):
        payload = tdx.runtime_measurements(ev.cpu.event_log).get("gpu-attestation")
        try:
            event = json.loads(bytes.fromhex(payload or ""))
        except ValueError:
            return "not_measured"
        if event.get("evidence_sha256") != hashlib.sha256(record).hexdigest():
            return "not_measured"
    return None


def check_challenge(ch: IssuedChallenge | None, session_pubkey: bytes) -> Verdict | None:
    """None if the challenge is known, unused, unexpired and was issued to this session."""
    if ch is None:
        return Verdict("challenge", "unknown")
    if ch.used:
        return Verdict("challenge", "reused")
    if now_ms() > ch.expires_at:
        return Verdict("challenge", "expired")
    if ch.session_pubkey != session_pubkey:
        return Verdict("challenge", "wrong_session")
    return None


def verify_evidence(
    ev: EvidenceObject,
    ch: IssuedChallenge | None,
    *,
    session_pubkey: bytes,
    allow_fake_quotes: bool = True,
    require_gpus: bool = True,
    manifest: dict[str, Any] | None = None,
    expected_compose_hashes: list[str] | None = None,
    binding_level: int = 1,
) -> Verdict:
    """Platform-side checks on one evidence object. The caller marks the challenge used.
    `binding_level` is what the box declared at join: binding 2 needs `engine`, binding 1
    refuses one."""
    refusal = check_challenge(ch, session_pubkey)
    if refusal is not None:
        return refusal
    assert ch is not None
    if ch.model_release_id is not None and ev.model_release_id != ch.model_release_id:
        return Verdict("model_release_id", "not_the_requested_release")
    if (binding_level >= 2) != (ev.engine is not None):
        return Verdict("report_data", "engine_not_as_declared")
    engine = (
        binding.Engine(release_id=ev.engine.release_id, digest=ev.engine.digest)
        if ev.engine is not None
        else None
    )
    try:
        rd = binding.report_data(ch.nonce, session_pubkey, ev.model_release_id, engine)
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
    if require_gpus:
        gpu_refusal = _boot_gpu_check(ev, kind)
        if gpu_refusal is not None:
            return Verdict("gpu_evidence", gpu_refusal, kind)
    measurements = None
    if kind == "tdx" and isinstance(ev.cpu.event_log, list):
        measurements, refusal = check_measurements(
            bytes.fromhex(ev.cpu.quote), ev.cpu.event_log, expected_compose_hashes or []
        )
        if refusal is not None:
            return refusal
    if manifest is not None and ch.purpose != "admission" and ev.weight_hashes.files:
        pins = {f["path"]: f["sha256"] for f in manifest.get("files", [])}
        if any(pins.get(p) != h for p, h in ev.weight_hashes.files.items()):
            return Verdict("weights", "hash_not_pinned", kind)
    return Verdict(None, "", kind, measurements)
