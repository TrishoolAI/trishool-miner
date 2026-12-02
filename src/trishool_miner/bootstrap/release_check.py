"""Decide whether a boot quote is the pinned dev-h100x1 release.

`check_box_release` is a gate for `image/releases/r1.json`. The agent does not
call it. The record stays `draft` until a person marks it `allowed`. A draft
returns `release_not_allowed` even when the quote matches.

The compose hash is the `compose-hash` event recovered by replaying the event
log. A hash carried next to the log is ignored. Replay is sha384 from 48 zero
bytes over each event digest, which is how dstack 0.6.6 extends an RTMR.

dstack 0.6.6 extends an `os-image-hash` event only after a KMS key response.
The TPM boot behind this record has no such event. The recorded OS hash is the
unified image hash both boots reported, the sha256 of the UKI `sha256sum.txt`
(`digest.txt` for `dstack-0.6.6`). When the event is present it must carry
that same hash.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

QUOTE_HEADER_LEN = 48
TDX_TEE_TYPE = 0x81
DSTACK_RUNTIME_EVENT_TYPE = 0x08000001
RTMR_LEN = 48
MRTD_OFFSET = 136
RTMR_OFFSET = 328
RELEASE_PATH = Path(__file__).resolve().parents[3] / "image" / "releases" / "r1.json"
SIZE_FIELDS = ("machine_type", "vcpus", "memory_mb", "disk_gb")
MR_NAMES = ("mrtd", "rtmr0", "rtmr1", "rtmr2")


def check_box_release(evidence: Mapping[str, Any], profile_id: str) -> str:
    """Return ok, or os_image, compose_hash, measurements, or release_not_allowed."""
    record = _profile(profile_id)
    if record is None:
        return "release_not_allowed"
    registers = _quote_registers(evidence.get("quote"))
    if registers is None:
        return "measurements"
    if any(registers[name].hex() != str(record.get(name)) for name in MR_NAMES):
        return "measurements"
    if not _size_matches(evidence.get("vm_size"), record.get("vm_size")):
        return "measurements"
    events = evidence.get("event_log")
    if not isinstance(events, list) or not _compose_matches(events, registers, record):
        return "compose_hash"
    if not _os_image_matches(evidence, events, record.get("os_image_hash")):
        return "os_image"
    return "ok"


def _profile(profile_id: str) -> dict[str, Any] | None:
    release = _load_release()
    if not isinstance(release, dict) or release.get("status") != "allowed":
        return None
    profiles = release.get("profiles")
    if not isinstance(profiles, dict):
        return None
    record = profiles.get(profile_id)
    return record if isinstance(record, dict) else None


def _load_release() -> dict[str, Any] | None:
    try:
        loaded = json.loads(RELEASE_PATH.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _quote_registers(quote: Any) -> dict[str, bytes] | None:
    raw = _quote_bytes(quote)
    if raw is None:
        return None
    try:
        return {
            "mrtd": _field(raw, MRTD_OFFSET, RTMR_LEN),
            "rtmr0": _field(raw, RTMR_OFFSET, RTMR_LEN),
            "rtmr1": _field(raw, RTMR_OFFSET + RTMR_LEN, RTMR_LEN),
            "rtmr2": _field(raw, RTMR_OFFSET + 2 * RTMR_LEN, RTMR_LEN),
            "rtmr3": _field(raw, RTMR_OFFSET + 3 * RTMR_LEN, RTMR_LEN),
        }
    except ValueError:
        return None


def _quote_bytes(quote: Any) -> bytes | None:
    if isinstance(quote, bytes):
        return quote
    if isinstance(quote, str):
        try:
            return bytes.fromhex(quote)
        except ValueError:
            return None
    return None


def _body_offset(raw: bytes) -> int:
    if len(raw) < QUOTE_HEADER_LEN or int.from_bytes(raw[4:8], "little") != TDX_TEE_TYPE:
        raise ValueError("quote")
    version = int.from_bytes(raw[0:2], "little")
    if version == 4:
        return QUOTE_HEADER_LEN
    if version == 5:
        return QUOTE_HEADER_LEN + 6
    raise ValueError("quote")


def _field(raw: bytes, offset: int, length: int) -> bytes:
    start = _body_offset(raw) + offset
    if len(raw) < start + length:
        raise ValueError("quote")
    return raw[start : start + length]


def _size_matches(got: Any, recorded: Any) -> bool:
    if not isinstance(got, Mapping) or not isinstance(recorded, Mapping):
        return False
    for key in SIZE_FIELDS:
        if got.get(key) != recorded.get(key):
            return False
    return _gpus(got.get("gpus")) == _gpus(recorded.get("gpus"))


def _gpus(value: Any) -> list[tuple[Any, Any]] | None:
    if not isinstance(value, list):
        return None
    found: list[tuple[Any, Any]] = []
    for item in value:
        if not isinstance(item, Mapping) or set(item) != {"type", "count"}:
            return None
        found.append((item.get("type"), item.get("count")))
    return found


def _compose_matches(
    events: list[Any], registers: Mapping[str, bytes], record: Mapping[str, Any]
) -> bool:
    parsed = [event for event in events if isinstance(event, dict)]
    if len(parsed) != len(events):
        return False
    for imr in range(4):
        if _replay(parsed, imr) != registers[f"rtmr{imr}"]:
            return False
    if not all(_event_digest_ok(event) for event in parsed if _is_runtime(event)):
        return False
    payload = _event_payload(parsed, "compose-hash")
    recorded = record.get("compose_hash")
    return (
        isinstance(payload, str)
        and isinstance(recorded, str)
        and payload.lower() == recorded.lower()
    )


def _os_image_matches(evidence: Mapping[str, Any], events: list[Any], recorded: Any) -> bool:
    if not isinstance(recorded, str) or not recorded:
        return False
    claimed = evidence.get("os_image_hash")
    if not isinstance(claimed, str) or claimed.lower() != recorded.lower():
        return False
    parsed = [event for event in events if isinstance(event, dict)]
    event_payload = _event_payload(parsed, "os-image-hash")
    if event_payload is None:
        return True
    event = _named_event(parsed, "os-image-hash")
    return (
        event is not None and _event_digest_ok(event) and event_payload.lower() == recorded.lower()
    )


def _replay(events: list[dict[str, Any]], imr: int) -> bytes:
    register = bytes(RTMR_LEN)
    for event in events:
        if event.get("imr") != imr:
            continue
        digest = _hex(event.get("digest"))
        if digest is None:
            return b""
        register = hashlib.sha384(register + digest).digest()
    return register


def _is_runtime(event: Mapping[str, Any]) -> bool:
    return event.get("imr") == 3 and event.get("event_type") == DSTACK_RUNTIME_EVENT_TYPE


def _event_digest_ok(event: Mapping[str, Any]) -> bool:
    preimage = _event_preimage(event)
    digest = _hex(event.get("digest"))
    if preimage is None or digest is None:
        return False
    supplied = event.get("preimage")
    if supplied is not None and supplied != preimage.hex():
        return False
    return hashlib.sha384(preimage).digest() == digest


def _event_preimage(event: Mapping[str, Any]) -> bytes | None:
    name = event.get("event")
    payload = _hex(event.get("event_payload"))
    if (
        not isinstance(name, str)
        or payload is None
        or event.get("event_type") != DSTACK_RUNTIME_EVENT_TYPE
    ):
        return None
    version = event.get("version", 1)
    if version == 1:
        if ":" in name:
            return None
        head = DSTACK_RUNTIME_EVENT_TYPE.to_bytes(4, "little")
        return head + b":" + name.encode() + b":" + payload
    if version == 2:
        body = {"name": name, "payload": payload.hex(), "type": DSTACK_RUNTIME_EVENT_TYPE}
        return json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode()
    return None


def _event_payload(events: list[dict[str, Any]], name: str) -> str | None:
    event = _named_event(events, name)
    if event is None:
        return None
    payload = event.get("event_payload")
    return payload if isinstance(payload, str) else None


def _named_event(events: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    found: dict[str, Any] | None = None
    for event in events:
        if _is_runtime(event) and event.get("event") == name:
            found = event
    return found


def _hex(value: Any) -> bytes | None:
    if not isinstance(value, str):
        return None
    try:
        return bytes.fromhex(value)
    except ValueError:
        return None
