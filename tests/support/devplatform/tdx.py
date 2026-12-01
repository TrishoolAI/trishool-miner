"""Pure TDX quote / dstack runtime event helpers (RTMR replay, event digests).

Formulas follow dstack v0.6.6: `cc-eventlog/src/runtime_events.rs` (preimage, digest, replay) and
`cc-eventlog/src/tdx.rs` (JSON field names).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

QUOTE_HEADER_LEN = 48
TDX_TEE_TYPE = 0x81
DSTACK_RUNTIME_EVENT_TYPE = 0x08000001
RTMR_LEN = 48
# offsets inside the TD report body
MRTD_OFFSET = 136
RTMR_OFFSET = 328


def _body_offset(raw: bytes) -> int:
    if len(raw) < QUOTE_HEADER_LEN:
        raise ValueError("quote too short")
    if int.from_bytes(raw[4:8], "little") != TDX_TEE_TYPE:
        raise ValueError("not a TDX quote")
    version = int.from_bytes(raw[0:2], "little")
    if version == 4:
        return QUOTE_HEADER_LEN
    if version == 5:
        return QUOTE_HEADER_LEN + 6  # body type u16 + body size u32
    raise ValueError(f"unsupported quote version {version}")


def _field(raw: bytes, offset: int, length: int) -> bytes:
    start = _body_offset(raw) + offset
    if len(raw) < start + length:
        raise ValueError("quote too short")
    return raw[start : start + length]


def quote_rtmrs(raw_quote: bytes) -> list[bytes]:
    """RTMR0..RTMR3 (48 bytes each) of a TDX quote v4 or v5."""
    return [_field(raw_quote, RTMR_OFFSET + i * RTMR_LEN, RTMR_LEN) for i in range(4)]


def quote_mrtd(raw_quote: bytes) -> bytes:
    return _field(raw_quote, MRTD_OFFSET, RTMR_LEN)


def _hex(event: dict[str, Any], key: str) -> bytes:
    value = event.get(key)
    if not isinstance(value, str):
        raise ValueError(key)
    return bytes.fromhex(value)


def _version(event: dict[str, Any]) -> int:
    v = event.get("version", 1)
    if isinstance(v, bool) or not isinstance(v, int) or v not in (1, 2):
        raise ValueError("version")
    return v


def event_preimage(event: dict[str, Any]) -> bytes:
    """Bytes hashed to produce a dstack runtime event digest.

    V1: event_type_le(4) || ":" || name || ":" || payload.
    V2: JCS JSON {"name":..,"payload":hex,"type":134217729} (keys sorted, compact).
    """
    name, payload = event.get("event"), _hex(event, "event_payload")
    if not isinstance(name, str):
        raise ValueError("event")
    if _version(event) == 1:
        if ":" in name:
            raise ValueError("v1 name contains ':'")
        head = DSTACK_RUNTIME_EVENT_TYPE.to_bytes(4, "little")
        return head + b":" + name.encode() + b":" + payload
    obj = {"name": name, "payload": payload.hex(), "type": DSTACK_RUNTIME_EVENT_TYPE}
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode()


def event_digest_ok(event: dict[str, Any]) -> bool:
    """True if `digest` is the sha384 of the runtime event preimage (and any `preimage` matches)."""
    try:
        if event.get("event_type") != DSTACK_RUNTIME_EVENT_TYPE:
            return False
        pre = event_preimage(event)
        supplied = event.get("preimage")
        if supplied is not None and (not isinstance(supplied, str) or supplied != pre.hex()):
            return False
        return hashlib.sha384(pre).digest() == _hex(event, "digest")
    except ValueError:
        return False


def replay_rtmr(events: list[dict[str, Any]], imr: int = 3) -> bytes:
    """Replay: rtmr = sha384(rtmr || digest) from 48 zero bytes, over events with this imr."""
    rtmr = bytes(RTMR_LEN)
    for ev in events:
        if ev.get("imr") == imr:
            rtmr = hashlib.sha384(rtmr + _hex(ev, "digest")).digest()
    return rtmr


def runtime_measurements(events: list[dict[str, Any]]) -> dict[str, str]:
    """Event name -> payload hex for imr-3 dstack runtime events (last wins)."""
    out: dict[str, str] = {}
    for ev in events:
        if ev.get("imr") == 3 and ev.get("event_type") == DSTACK_RUNTIME_EVENT_TYPE:
            name, payload = ev.get("event"), ev.get("event_payload")
            if isinstance(name, str) and isinstance(payload, str):
                out[name] = payload
    return out
