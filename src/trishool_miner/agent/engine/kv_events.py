"""Engine cache-event batches, decoded inside the box. Tokens never leave this module's caller
except as the block index the cache map walks. The wire format is the msgpack batch vLLM 0.34
publishes: `[timestamp, events]`, each event a dict tagged with `type`. SGLang 1.0.1 sends
`[timestamp, events, dp_rank]` with extra fields (ignored here) and signed 64-bit block hashes,
read as their 8 two's-complement bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Stored:
    parent: bytes | None
    blocks: tuple[tuple[bytes, tuple[int, ...]], ...]


@dataclass(frozen=True)
class Removed:
    hashes: tuple[bytes, ...]


@dataclass(frozen=True)
class Cleared:
    pass


Event = Stored | Removed | Cleared


def decode_batch(batch: Any) -> list[Event]:
    """Events in one batch. An unfamiliar batch yields nothing, which the map treats as silence."""
    events = batch[1] if isinstance(batch, list) and len(batch) >= 2 else batch
    if isinstance(events, dict):
        events = [events]
    if not isinstance(events, list):
        return []
    decoded: list[Event] = []
    for item in events:
        event = _one(_as_dict(item))
        if event is not None:
            decoded.append(event)
    return decoded


def _one(event: dict[str, Any] | None) -> Event | None:
    if event is None:
        return None
    kind = event.get("type")
    if kind == "AllBlocksCleared":
        return Cleared()
    if kind == "BlockRemoved":
        hashes = _hashes(event.get("block_hashes"))
        return Removed(tuple(hashes)) if hashes is not None else None
    if kind == "BlockStored":
        return _stored(event)
    return None


def _stored(event: dict[str, Any]) -> Stored | None:
    raw_hashes = event.get("block_hashes")
    token_ids = event.get("token_ids")
    block_size = event.get("block_size")
    if not isinstance(raw_hashes, list) or not raw_hashes:
        return None
    if (
        not isinstance(token_ids, list)
        or isinstance(block_size, bool)
        or not isinstance(block_size, int)
    ):
        return None
    if block_size < 1 or len(token_ids) != len(raw_hashes) * block_size:
        return None
    if any(isinstance(token, bool) or not isinstance(token, int) for token in token_ids):
        return None
    hashes = _hashes(raw_hashes)
    if hashes is None:
        return None
    parent_raw = event.get("parent_block_hash")
    parent = None if parent_raw is None else normalize_hash(parent_raw)
    if parent_raw is not None and parent is None:
        return None
    blocks = tuple(
        (digest, tuple(token_ids[index * block_size : (index + 1) * block_size]))
        for index, digest in enumerate(hashes)
    )
    return Stored(parent, blocks)


def _hashes(value: Any) -> list[bytes] | None:
    if not isinstance(value, list) or not value:
        return None
    found: list[bytes] = []
    for item in value:
        digest = normalize_hash(item)
        if digest is None:
            return None
        found.append(digest)
    return found


def normalize_hash(value: Any) -> bytes | None:
    if isinstance(value, bytes) and value:
        return value
    if isinstance(value, bytearray) and value:
        return bytes(value)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        width = max(1, (value.bit_length() + 7) // 8)
        return value.to_bytes(width, "big")
    if isinstance(value, int) and not isinstance(value, bool) and value >= -(2**63):
        return value.to_bytes(8, "big", signed=True)
    if isinstance(value, str) and value:
        try:
            return bytes.fromhex(value)
        except ValueError:
            return None
    return None


def _as_dict(value: Any) -> dict[str, Any] | None:
    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
        value = {"type": value[0], **value[1]} if isinstance(value[1], dict) else None
    if not isinstance(value, dict):
        return None
    out: dict[str, Any] = {}
    for key, item in value.items():
        name = key.decode() if isinstance(key, bytes) else key
        if isinstance(name, str):
            out[name] = item
    return out
