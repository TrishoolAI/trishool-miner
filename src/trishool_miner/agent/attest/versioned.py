from __future__ import annotations

from typing import Any

import msgpack

from trishool_miner.agent.attest.dstack import AttestError

_BYTES_KEYS = frozenset(
    {"quote", "report_data", "digest", "event_payload", "message", "signature", "ak_cert"}
)


def _bad() -> AttestError:
    return AttestError("dstack_bad_response")


def decode_attestation(raw: bytes) -> dict[str, Any]:
    """Decode a dstack VersionedAttestation (MessagePack map, version 1)."""
    if not raw or raw[0] == 0x00:
        raise _bad()
    try:
        obj = msgpack.unpackb(raw, raw=False, strict_map_key=False)
    except Exception as exc:
        raise _bad() from exc
    if not isinstance(obj, dict) or obj.get("version") != 1:
        raise _bad()
    if not isinstance(obj.get("platform"), dict) or not isinstance(obj.get("stack"), dict):
        raise _bad()
    return obj


def to_bytes(value: Any) -> bytes:
    """Bytes from msgpack bin, a list of ints 0..255, or a hex string."""
    if isinstance(value, bytes | bytearray):
        return bytes(value)
    if isinstance(value, list) and all(
        isinstance(i, int) and not isinstance(i, bool) and 0 <= i <= 255 for i in value
    ):
        return bytes(value)
    if isinstance(value, str):
        try:
            return bytes.fromhex(value)
        except ValueError as exc:
            raise _bad() from exc
    raise _bad()


def json_safe(value: Any, key: str | None = None) -> Any:
    """Recursively convert bytes (and known byte-list fields) to lowercase hex strings."""
    if isinstance(value, bytes | bytearray):
        return bytes(value).hex()
    if isinstance(value, dict):
        return {str(k): json_safe(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        if key in _BYTES_KEYS and all(
            isinstance(i, int) and not isinstance(i, bool) and 0 <= i <= 255 for i in value
        ):
            return bytes(value).hex()
        return [json_safe(v) for v in value]
    return value


def _section(att: dict[str, Any], name: str) -> dict[str, Any]:
    data = att.get(name, {}).get("data")
    if not isinstance(data, dict):
        raise _bad()
    return data


def platform_kind(att: dict[str, Any]) -> str:
    kind = att.get("platform", {}).get("kind")
    if not isinstance(kind, str):
        raise _bad()
    return kind


def quote(att: dict[str, Any]) -> bytes:
    return to_bytes(_section(att, "platform").get("quote"))


def event_log(att: dict[str, Any]) -> list[Any]:
    events = _section(att, "platform").get("event_log", [])
    if not isinstance(events, list):
        raise _bad()
    out = json_safe(events)
    assert isinstance(out, list)  # noqa: S101
    return out


def tpm_quote(att: dict[str, Any]) -> dict[str, Any] | None:
    tpm = _section(att, "platform").get("tpm_quote")
    if tpm is None:
        return None
    if not isinstance(tpm, dict):
        raise _bad()
    out = json_safe(tpm)
    assert isinstance(out, dict)  # noqa: S101
    return out


def report_data(att: dict[str, Any]) -> bytes:
    rd = to_bytes(_section(att, "stack").get("report_data"))
    if len(rd) != 64:
        raise _bad()
    return rd


def runtime_events(att: dict[str, Any]) -> list[Any]:
    events = _section(att, "stack").get("runtime_events", [])
    if not isinstance(events, list):
        raise _bad()
    out = json_safe(events)
    assert isinstance(out, list)  # noqa: S101
    return out


def config(att: dict[str, Any]) -> str:
    cfg = _section(att, "stack").get("config", "")
    if not isinstance(cfg, str):
        raise _bad()
    return cfg
